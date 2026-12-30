"""The DJ interface (shared by the browser version and the desktop app): upload a song, pick a
genre or describe one, tweak tempo/key/instruments, listen."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import uuid
from importlib import resources

from flask import Flask, abort, jsonify, request, send_from_directory

from . import genres as genre_lib
from . import settings
from .instruments import CATEGORIES, DEFAULT_PARTS, VOICES, Layer, default_layer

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
    lock = threading.Lock()
    rendering = threading.Lock()  # one remix at a time: two at once can use up all the memory
    settings.apply()

    def _song(song_id: str) -> dict:
        if song_id not in songs:
            abort(404, "song not found; load it again")
        return songs[song_id]

    def _register(path: str, name: str) -> dict:
        from .analysis import analyze
        from .audio import SR, load

        try:
            info = analyze(load(path), SR).summary()
        except Exception as e:  # unreadable audio
            abort(400, f"could not read audio: {e}")
        info["name"] = name
        song_id = uuid.uuid4().hex[:12]
        songs[song_id] = {"path": path, "name": name, "analysis": info}
        return {"id": song_id, "url": f"/song/{song_id}", "analysis": info}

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
            abort(400, f"unsupported file type {ext}")
        path = os.path.join(work, uuid.uuid4().hex[:12] + ext)
        f.save(path)
        return jsonify(_register(path, os.path.basename(f.filename)))

    @app.post("/api/open_path")
    def open_path():
        if not desktop:
            abort(403)
        path = str((request.get_json(force=True) or {}).get("path", ""))
        if os.path.splitext(path)[1].lower() not in ALLOWED or not os.path.isfile(path):
            abort(400, "not an audio file")
        return jsonify(_register(path, os.path.basename(path)))

    @app.get("/song/<song_id>")
    def song_audio(song_id: str):
        path = _song(song_id)["path"]
        return send_from_directory(os.path.dirname(path), os.path.basename(path))

    def _run(job_id: str, song_path: str, params: dict) -> None:
        if rendering.locked():
            with lock:
                jobs[job_id]["log"].append("waiting for the remix before this one to finish")
        with rendering:
            _render(job_id, song_path, params)

    def _render(job_id: str, song_path: str, params: dict) -> None:
        job = jobs[job_id]

        def say(msg: str) -> None:
            with lock:
                job["log"].append(msg)

        try:
            from .audio import load, save
            from .pipeline import transform

            genre = None
            if params.get("style"):
                from .stylist import design_genre

                say(f"asking Claude to design '{params['style']}'")
                genre = design_genre(params["style"])
                say(f"designed '{genre.name}': {genre.description}")
                job["genre"] = genre.to_dict()
            mashup_path = songs.get(str(params.get("mashup_id") or ""), {}).get("path")
            opts = params_to_options(params, genre, load(mashup_path) if mashup_path else None)
            opts.title = next((s["name"] for s in songs.values() if s["path"] == song_path), "")
            result = transform(load(song_path), opts=opts, progress=say)
            ext = params.get("format") if params.get("format") in ("mp3", "wav", "flac") else "mp3"
            name = f"{job_id}.{ext}"
            save(os.path.join(work, name), result.audio, result.sr)
            with lock:
                job.update(status="done", url=f"/files/{name}", file=name, summary=result.summary())
        except SystemExit as e:
            with lock:
                job.update(status="error", error=str(e))
        except Exception as e:
            from .claude import explain

            log.exception("remix failed")
            with lock:
                job.update(status="error", error=explain(e))

    @app.post("/api/transform")
    def start_transform():
        params = request.get_json(force=True) or {}
        song = _song(str(params.get("id", "")))
        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {"status": "running", "log": [], "song": song["name"]}
        threading.Thread(target=_run, args=(job_id, song["path"], params), daemon=True).start()
        return jsonify({"job": job_id})

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if not job:
            abort(404)
        with lock:
            return jsonify(dict(job))

    @app.get("/files/<path:name>")
    def files(name: str):
        return send_from_directory(work, os.path.basename(name))

    app.config["WORKDIR"] = work
    return app


def _genre_json(g: genre_lib.Genre, full: bool = False) -> dict:
    d = {"name": g.name, "label": g.label, "description": g.description, "bpm_range": g.bpm_range,
         "category": g.category, "tags": g.tags}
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
        bpm=_num(params, "bpm"), tempo=_num(params, "tempo"), semitones=_num(params, "pitch", 0.0),
        varispeed=_num(params, "varispeed", 0.0),
        drums_from=params.get("drums_from") or None, instruments_from=params.get("instruments_from") or None,
        layers=layers, add=[_layer(s) for s in params.get("add", [])], intensity=_num(params, "intensity", 1.0),
        swing=_num(params, "swing"), builds=None if builds in (None, "") else bool(builds),
        voice=voice, stems={k: float(x) for k, x in (params.get("stems") or {}).items() if x not in (None, "")},
        separation=params.get("separation") or "auto",
        closeness=min(1.0, max(0.0, _num(params, "closeness", 0.75))), timing=min(1.0, max(0.0, _num(params, "timing", 0.85))), drop_sound=str(params.get("drop_sound") or "match"), remove_drums=bool(params.get("no_drums")),
        mashup=mashup, mashup_part=params.get("mashup_part") or "vocals", mashup_level=_num(params, "mashup_level", 1.0),
        effects=list(fx), eq=tuple(float(x) for x in eq), low_cut=_num(params, "low_cut", 0.0),
        high_cut=_num(params, "high_cut", 0.0), width=_num(params, "width", 1.0), loudness=_num(params, "loudness", -14.0),
        fade_in=_num(params, "fade_in", 0.01), fade_out=_num(params, "fade_out", 0.5),
        intro_bars=int(_num(params, "intro_bars", 0)), outro_bars=int(_num(params, "outro_bars", 0)),
        stutter=int(_num(params, "stutter", 0)), tape_stop=bool(params.get("tape_stop")), reverse=bool(params.get("reverse")),
        ai_backend=params.get("ai") or None, ai_mix=_num(params, "ai_mix", 1.0), ai_prompt=params.get("ai_prompt") or None,
        start=_num(params, "start", 0.0), end=_num(params, "end"),
    )
