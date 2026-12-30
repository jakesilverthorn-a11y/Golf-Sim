"""The DJ interface (shared by the browser version and the desktop app): upload a song, pick a
genre or describe one, tweak tempo/key/instruments, listen."""

from __future__ import annotations

import ipaddress
import logging
import os
import tempfile
import threading
import uuid
from importlib import resources
from urllib.parse import urlsplit

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from . import genres as genre_lib
from . import library, settings
from .instruments import CATEGORIES, DEFAULT_PARTS, VOICES, Layer, default_layer
from .progress import PREPARE, SPLIT, STAGES, Cancelled, Tracker, times

log = logging.getLogger("djai")
ALLOWED = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus", ".wma"}


def create_app(workdir: str | None = None, desktop: bool = False) -> Flask:
    """desktop=True enables opening files by path (the desktop app's native file dialog)."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
    work = workdir or os.path.join(tempfile.gettempdir(), "ai-dj")
    os.makedirs(work, exist_ok=True)
    songs: dict[str, dict] = {}  # id -> {"path", "name", "analysis"}
    jobs: dict[str, dict] = {}
    trackers: dict[str, dict] = {}  # job id -> {"tracker", "cancel"}
    lock = threading.Lock()
    rendering = threading.Lock()  # one remix at a time: two at once can use up all the memory
    settings.apply()

    @app.before_request
    def _only_our_own_page():
        """Other websites open in a browser can reach this server too; they get nothing."""
        host = urlsplit(f"//{request.host}").hostname or ""
        try:
            known = host == "localhost" or bool(ipaddress.ip_address(host))
        except ValueError:  # some other site's name, pointed at this computer
            known = False
        origin = request.headers.get("Origin")
        if not known or (origin and urlsplit(origin).netloc != request.host):
            abort(403, "This only answers its own page.")

    @app.errorhandler(HTTPException)
    def _explain(e: HTTPException):
        return jsonify({"error": e.description}), e.code

    def _song(song_id: str) -> dict:
        if song_id not in songs:
            abort(404, "song not found; load it again")
        return songs[song_id]

    def _register(path: str, name: str, second: bool = False) -> dict:
        """second: it is for a mash-up with the song that is already there."""
        from .audio import SR, load
        from .pipeline import analyse_once

        try:
            y = load(path)
        except Exception:
            log.warning("could not read %s", os.path.splitext(path)[1], exc_info=True)
            abort(400, "This file can't be read as music. It may be damaged, or locked to the app it came from "
                       "(songs saved inside Spotify or Apple Music can't be opened anywhere else).")
        if y.shape[1] < 3 * SR:
            abort(400, "This is shorter than three seconds, too short to remix.")
        if abs(y).max() < 1e-4:
            abort(400, "This file is silent.")
        info = analyse_once(y, SR).summary()
        info["name"] = name
        song_id = uuid.uuid4().hex[:12]
        song = songs[song_id] = {"path": path, "name": name, "analysis": info, "ready": False, "second": second}
        return {"id": song_id, "url": f"/song/{song_id}", "analysis": info, "preparing": _prepare(song)}

    @app.get("/")
    def index():
        return resources.files("djai").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/api/options")
    def options():
        from .pipeline import EFFECTS, MODES
        from .models import runtime_available
        from .stems import demucs_available
        from .voice import COLOURS, HARMONIES, PRESETS

        return jsonify({
            "genres": [_genre_json(g) for g in genre_lib.GENRES.values()],
            "genre_categories": list(genre_lib.by_category()),
            "modes": [{"name": k, "label": m.label, "description": m.description} for k, m in MODES.items()],
            "voices": [{"name": k, "label": v.get("label", k)} for k, v in PRESETS.items()],
            "harmonies": list(HARMONIES),
            "colours": list(COLOURS),
            "instruments": sorted(VOICES),
            "instrument_categories": CATEGORIES,
            "default_parts": {k: {"pattern": v[0], "notes": v[1], "octave": v[2], "length": v[3]} for k, v in DEFAULT_PARTS.items()},
            "default_patterns": {k: v[0] for k, v in DEFAULT_PARTS.items()},
            "effects": [{"name": k, "label": label} for k, (label, _) in EFFECTS.items()],
            "demucs": demucs_available(),
            "neural": runtime_available(),
            "desktop": desktop,
            "settings": settings.status(),
        })

    @app.get("/api/genre")
    def genre_detail():
        """A genre (optionally fused with another's drums/instruments) with its full parts list."""
        try:
            g = _genre_from(request.args)
        except KeyError as e:
            abort(404, str(e))
        if g is None:
            abort(400, "no genre")
        return jsonify(_genre_json(g, full=True))

    @app.post("/api/plan")
    def plan():
        from .claude import explain
        from .producer import plan_remix

        body = request.get_json(force=True) or {}
        text = str(body.get("text", "")).strip()
        if not text:
            abort(400, "describe the remix you want")
        analysis = songs.get(str(body.get("id", "")), {}).get("analysis")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return jsonify({"error": "Add your Anthropic API key in Settings to use the AI producer."}), 400
        try:
            return jsonify(plan_remix(text, analysis))
        except Exception as e:
            log.exception("AI producer failed")
            return jsonify({"error": explain(e)}), 502

    @app.get("/api/settings")
    def get_settings():
        return jsonify(settings.status())

    @app.post("/api/settings")
    def put_settings():
        settings.save(request.get_json(force=True) or {})
        return jsonify(settings.status())

    @app.post("/api/upload")
    def upload():
        f = request.files.get("file")
        if not f or not f.filename:
            abort(400, "no file")
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED:
            abort(400, f"{ext or 'This'} is not a kind of music file the app knows. Use MP3, WAV, FLAC, M4A, AAC, OGG, OPUS, AIFF or WMA.")
        path = os.path.join(work, uuid.uuid4().hex[:12] + ext)
        f.save(path)
        return jsonify(_register(path, os.path.basename(f.filename), bool(request.form.get("second"))))

    @app.post("/api/open_path")
    def open_path():
        if not desktop:
            abort(403)
        asked = request.get_json(force=True) or {}
        path = str(asked.get("path", ""))
        if os.path.splitext(path)[1].lower() not in ALLOWED or not os.path.isfile(path):
            abort(400, "That file is not there any more, or is not a music file.")
        return jsonify(_register(path, os.path.basename(path), bool(asked.get("second"))))

    @app.get("/song/<song_id>")
    def song_audio(song_id: str):
        path = _song(song_id)["path"]
        return send_from_directory(os.path.dirname(path), os.path.basename(path))

    def _start(song: dict, work_on, stages) -> str:
        """Run work_on(job, say) in the background. One at a time: two at once can use up all the memory."""
        job_id = uuid.uuid4().hex[:12]
        job = jobs[job_id] = {"status": "running", "log": [], "song": song["name"], "progress": 0.0, "left": None}
        track = trackers[job_id] = {"tracker": None, "cancel": False}
        seconds = float(song["analysis"].get("duration_sec") or 200)

        def say(msg: str) -> None:
            if track["cancel"]:
                raise Cancelled
            if track["tracker"]:
                track["tracker"].hear(msg)
            with lock:  # "isolating the vocals: 45%" replaces its own 40%
                log_ = job["log"]
                head = msg.split(":")[0]
                if log_ and msg.endswith("%") and log_[-1].endswith("%") and log_[-1].split(":")[0] == head:
                    log_[-1] = msg
                else:
                    log_.append(msg)

        def run() -> None:
            waited = rendering.locked()
            if waited:
                with lock:
                    job["log"].append("waiting for the work before this to finish")
            while not rendering.acquire(timeout=0.2):
                if track["cancel"]:
                    with lock:
                        job.update(status="cancelled")
                    return
            try:
                try:
                    if waited and stages is not None:
                        with lock:
                            job["log"].clear()
                    track["tracker"] = Tracker(seconds, stages() if callable(stages) else stages)
                    say("starting")
                    work_on(job, say)
                    track["cancel"] = False  # too late for that now
                    say("done")
                    track["tracker"].finish()
                    with lock:
                        job.update(status="done", progress=1.0, left=0)
                except Cancelled:
                    with lock:
                        job.update(status="cancelled")
                except SystemExit as e:
                    with lock:
                        job.update(status="error", error=str(e))
                except Exception as e:
                    from .claude import explain

                    log.exception("the work on %s failed", job["song"])
                    with lock:
                        job.update(status="error", error=explain(e))
            finally:
                rendering.release()

        threading.Thread(target=run, daemon=True).start()
        return job_id

    def _cancel(job_id: str | None) -> None:
        if job_id in trackers:
            trackers[job_id]["cancel"] = True

    def _prepare(song: dict) -> str | None:
        """Take a song apart as soon as it is loaded, so that remixes of it start right away."""
        from .models import runtime_available

        if not runtime_available():
            return None

        def work_on(job, say):
            from .audio import SR, load
            from .stems import prepare, separate

            if song["second"]:  # only its parts are used
                separate(load(song["path"]), SR, progress=say)
            else:
                prepare(load(song["path"]), SR, say)
            song["ready"] = True

        for other in songs.values():  # only the newest song is worth the wait, and the newest to mix with it
            if other is not song and other["second"] == song["second"]:
                _cancel(other.get("preparing"))
        song["preparing"] = _start(song, work_on, PREPARE)
        return song["preparing"]

    def _remix(song: dict, params: dict):
        def work_on(job, say):
            from .audio import load, save
            from .pipeline import transform

            genre = None
            design = params.get("design") or {}
            if params.get("style") and design.get("style") == params["style"]:  # one thing changed, not the style
                genre = genre_lib.Genre.from_dict(design["genre"])
            elif params.get("style"):
                from .stylist import design_genre

                say(f"asking Claude to design '{params['style']}'")
                genre = design_genre(params["style"])
                say(f"designed '{genre.name}': {genre.description}")
                job["genre"] = genre.to_dict()
            second = songs.get(str(params.get("mashup_id") or ""), {})
            mashup_path = second.get("path")
            opts = params_to_options(params, genre, load(mashup_path) if mashup_path else None)
            opts.title = song["name"]
            result = transform(load(song["path"]), opts=opts, progress=say)
            say("saving")
            ext = params.get("format") if params.get("format") in ("mp3", "wav", "flac") else "mp3"
            remix_id = uuid.uuid4().hex[:12]
            name, summary = f"{remix_id}.{ext}", result.summary()
            path = os.path.join(library.folder(), name)
            try:
                save(path, result.audio, result.sr)
                say("keeping it")  # the last chance to notice Cancel
            except BaseException:
                if os.path.exists(path):
                    os.remove(path)
                raise
            kept = {k: v for k, v in params.items() if k not in ("id", "mashup_id", "mashup_name", "label", "design")}
            if second:
                kept["mashup_name"] = second["name"]
            if params.get("style") and genre:
                kept["design"] = {"style": params["style"], "genre": genre.to_dict()}
            library.add({"id": remix_id, "file": name, "song": os.path.splitext(song["name"])[0], "label": str(params.get("label") or "remix")[:120],
                         "params": kept, "summary": summary})
            with lock:
                job.update(url=f"/files/{name}", file=name, remix=remix_id, summary=summary)
        return work_on

    @app.post("/api/transform")
    def start_transform():
        params = request.get_json(force=True) or {}
        song = _song(str(params.get("id", "")))
        needs, ready = _needs_stems(params), _whole_song(params)
        if not needs or not ready:  # nothing to wait for
            _cancel(song.get("preparing"))
        second = str(params.get("mashup_id") or "") if ready and params.get("mashup_part") != "full" else ""
        for i, other in songs.items():
            if other is not song and i != second:
                _cancel(other.get("preparing"))
        stages = lambda: [k for k in STAGES if (needs or k in ("analyse", "grid", "master")) and not (ready and song.get("ready") and k in SPLIT)]  # noqa: E731
        return jsonify({"job": _start(song, _remix(song, params), stages)})

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if not job:
            abort(404)
        tracker = trackers[job_id]["tracker"]
        with lock:
            if tracker and job["status"] == "running":
                job.update(tracker.state())
            return jsonify(dict(job, cancelling=trackers[job_id]["cancel"]))

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id: str):
        if job_id not in jobs:
            abort(404)
        _cancel(job_id)
        return jsonify({"ok": True})

    @app.get("/api/remixes")
    def list_remixes():
        return jsonify([dict(r, url=f"/files/{r['file']}") for r in library.remixes()])

    @app.delete("/api/remixes/<remix_id>")
    def delete_remix(remix_id: str):
        return jsonify({"ok": library.remove(remix_id)})

    @app.get("/api/presets")
    def get_presets():
        return jsonify(library.presets())

    @app.post("/api/presets")
    def put_presets():
        return jsonify(library.save_presets(request.get_json(force=True) or {}))

    @app.get("/files/<path:name>")
    def files(name: str):
        name = os.path.basename(name)
        return send_from_directory(library.folder() if os.path.isfile(os.path.join(library.folder(), name)) else work, name)

    app.config["WORKDIR"] = work
    return app


def _needs_stems(p: dict) -> bool:
    """Whether these settings take the song apart (a genre, a new voice, other parts) or only treat the whole mix."""
    from .pipeline import MODES

    mode = MODES.get(p.get("mode") or "none")
    voice = {k: v for k, v in (p.get("voice") or {}).items() if v not in (None, "", 0, False, "none", "natural")}
    voice.pop("harmony_level", None)
    levels = [v for v in (p.get("stems") or {}).values() if v not in (None, "", 1, 1.0)]
    return bool(p.get("genre") or p.get("style") or p.get("add") or p.get("layers") or p.get("drums_from") or p.get("instruments_from")
                or voice or levels or p.get("no_drums") or p.get("intro_bars") or p.get("outro_bars")
                or (mode and (mode.stems or mode.intro_bars or mode.outro_bars)))


def _whole_song(p: dict) -> bool:
    """Whether what was prepared when the song was loaded is of any use: the whole song, split the usual way."""
    return not p.get("start") and not p.get("end") and (p.get("separation") or "auto") in ("auto", "neural")


def _genre_json(g: genre_lib.Genre, full: bool = False) -> dict:
    d = {"name": g.name, "label": g.label, "description": g.description, "bpm_range": g.bpm_range,
         "category": g.category, "tags": g.tags, "builds": g.builds}
    if full:
        d.update(g.to_dict())
    return d


def _genre_from(args) -> genre_lib.Genre | None:
    base = args.get("genre") or args.get("name")
    drums, music = args.get("drums_from") or None, args.get("instruments_from") or None
    if not (base or drums or music):
        return None
    g = genre_lib.get(base) if base else genre_lib.get(music or drums)
    if drums or music:
        g = genre_lib.fuse(g, genre_lib.get(drums) if drums else None, genre_lib.get(music) if music else None)
    return g


def _num(params: dict, key: str, default=None):
    v = params.get(key)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number")


def _layer(spec) -> Layer:
    if isinstance(spec, str):
        from .cli import parse_layer

        return parse_layer(spec)
    spec = dict(spec)
    sound = str(spec.pop("sound", ""))
    allowed = {"pattern", "notes", "octave", "gain_db", "pan", "length", "follow_energy", "name"}
    kw = {k: v for k, v in spec.items() if k in allowed and v not in (None, "")}
    if "pattern" in kw:
        kw["pattern"] = "".join(c if c in "Xx-." else "." for c in str(kw["pattern"]))
        kw["pattern"] += "." * (-len(kw["pattern"]) % 16)
    for k in ("octave",):
        if k in kw:
            kw[k] = int(kw[k])
    for k in ("gain_db", "pan", "length"):
        if k in kw:
            kw[k] = float(kw[k])
    return default_layer(sound, **kw)


def params_to_options(params: dict, genre: genre_lib.Genre | None = None, mashup=None):
    """The app's JSON request -> TransformOptions (shared with tests)."""
    from .pipeline import TransformOptions
    from .voice import VoiceOptions

    if genre is None and params.get("genre"):
        genre = genre_lib.get(params["genre"])
    layers = None
    if params.get("layers") is not None:  # the parts editor sends the full, edited list
        layers = [_layer(l) for l in params["layers"] if not (isinstance(l, dict) and l.get("mute"))]
    fx = params.get("fx") or []
    if isinstance(fx, dict):
        fx = [f"{k}={float(v)}" for k, v in fx.items()]
    v = params.get("voice") or {}
    voice = None
    if v:
        voice = VoiceOptions(
            preset=v.get("preset") or "natural", level=_num(v, "level", 1.0), pitch=_num(v, "pitch"),
            formant=_num(v, "formant"), autotune=_num(v, "autotune", 0.0), harmony=v.get("harmony") or "none",
            harmony_level=_num(v, "harmony_level", 0.5), double=bool(v.get("double")), reverb=_num(v, "reverb", 0.0),
            echo=_num(v, "echo", 0.0), colour=v.get("colour") or "none",
        )
    eq = params.get("eq") or (0, 0, 0)
    builds = params.get("builds")
    return TransformOptions(
        genre=genre, mode=params.get("mode") or "none",
        bpm=_num(params, "bpm"), beat=_num(params, "beat"), tempo=_num(params, "tempo"), semitones=_num(params, "pitch", 0.0), auto_key=params.get("auto_key") is not False,
        varispeed=_num(params, "varispeed", 0.0),
        drums_from=params.get("drums_from") or None, instruments_from=params.get("instruments_from") or None,
        layers=layers, add=[_layer(s) for s in params.get("add", [])], intensity=_num(params, "intensity", 1.0),
        swing=_num(params, "swing"), builds=None if builds in (None, "") else bool(builds),
        voice=voice, stems={k: float(x) for k, x in (params.get("stems") or {}).items() if x not in (None, "")},
        separation=params.get("separation") or "auto",
        closeness=min(1.0, max(0.0, _num(params, "closeness", 0.75))), timing=min(1.0, max(0.0, _num(params, "timing", 0.85))), drop_sound=str(params.get("drop_sound") or "match"), take=int(_num(params, "take", 0) or 0), chorus=times(params.get("chorus")), remove_drums=bool(params.get("no_drums")),
        mashup=mashup, mashup_part=params.get("mashup_part") or "vocals", mashup_level=_num(params, "mashup_level", 1.0),
        effects=list(fx), eq=tuple(float(x) for x in eq), low_cut=_num(params, "low_cut", 0.0),
        high_cut=_num(params, "high_cut", 0.0), width=_num(params, "width", 1.0), loudness=_num(params, "loudness", -14.0),
        fade_in=_num(params, "fade_in", 0.01), fade_out=_num(params, "fade_out", 0.5),
        intro_bars=int(_num(params, "intro_bars", 0)), outro_bars=int(_num(params, "outro_bars", 0)),
        stutter=int(_num(params, "stutter", 0)), tape_stop=bool(params.get("tape_stop")), reverse=bool(params.get("reverse")),
        ai_backend=params.get("ai") or None, ai_mix=_num(params, "ai_mix", 1.0), ai_prompt=params.get("ai_prompt") or None,
        start=_num(params, "start", 0.0), end=_num(params, "end"),
    )
