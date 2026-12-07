"""The DJ interface (shared by the browser version and the desktop app): upload a song, pick a
genre or describe one, tweak tempo/key/instruments, listen."""

from __future__ import annotations

import os
import tempfile
import threading
import traceback
import uuid
from importlib import resources

from flask import Flask, abort, jsonify, request, send_from_directory

from . import genres as genre_lib
from . import settings
from .instruments import VOICES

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
        from .cli import DEFAULT_PARTS
        from .pipeline import EXTRA_EFFECTS

        return jsonify({
            "genres": [{"name": g.name, "description": g.description, "bpm_range": g.bpm_range} for g in genre_lib.GENRES.values()],
            "instruments": sorted(VOICES),
            "default_patterns": {k: v[0] for k, v in DEFAULT_PARTS.items()},
            "effects": list(EXTRA_EFFECTS),
            "desktop": desktop,
            "settings": settings.status(),
        })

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
        job = jobs[job_id]

        def say(msg: str) -> None:
            with lock:
                job["log"].append(msg)

        try:
            from .audio import load, save
            from .cli import parse_layer
            from .pipeline import TransformOptions, transform

            genre = None
            if params.get("style"):
                from .stylist import design_genre

                say(f"asking Claude to design '{params['style']}'")
                genre = design_genre(params["style"])
                say(f"designed '{genre.name}': {genre.description}")
                job["genre"] = genre.to_dict()
            elif params.get("genre"):
                genre = genre_lib.get(params["genre"])

            def num(key):
                v = params.get(key)
                return float(v) if v not in (None, "") else None

            opts = TransformOptions(
                genre=genre, bpm=num("bpm"), tempo=num("tempo"), semitones=num("pitch") or 0.0,
                add=[parse_layer(s) for s in params.get("add", [])], remove_drums=bool(params.get("no_drums")),
                effects=list(params.get("fx", [])), ai_backend=params.get("ai") or None,
                ai_mix=num("ai_mix") if num("ai_mix") is not None else 1.0, start=num("start") or 0.0, end=num("end"),
            )
            result = transform(load(song_path), opts=opts, progress=say)
            name = f"{job_id}.mp3"
            save(os.path.join(work, name), result.audio, result.sr)
            with lock:
                job.update(status="done", url=f"/files/{name}", file=name, summary=result.summary())
        except SystemExit as e:
            with lock:
                job.update(status="error", error=str(e))
        except Exception as e:
            traceback.print_exc()
            msg = f"{type(e).__name__}: {e}"
            if "api_key" in str(e).lower() or "authentication" in type(e).__name__.lower():
                msg += " (add your Anthropic API key in Settings)"
            with lock:
                job.update(status="error", error=msg)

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
