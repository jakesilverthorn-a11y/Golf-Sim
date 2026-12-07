"""Web DJ interface: upload a song, pick a genre or describe one, tweak tempo/key/instruments, listen."""

from __future__ import annotations

import os
import tempfile
import threading
import traceback
import uuid
from importlib import resources

from flask import Flask, abort, jsonify, request, send_from_directory

from . import genres as genre_lib
from .instruments import VOICES

ALLOWED = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus"}


def create_app(workdir: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
    work = workdir or os.path.join(tempfile.gettempdir(), "ai-dj")
    os.makedirs(work, exist_ok=True)
    jobs: dict[str, dict] = {}
    analyses: dict[str, dict] = {}
    lock = threading.Lock()

    def _song_path(song_id: str) -> str:
        if not song_id.isalnum():
            abort(400, "bad song id")
        for name in os.listdir(work):
            if name.startswith(song_id + ".") and not name.endswith(".json"):
                return os.path.join(work, name)
        abort(404, "song not found; upload it again")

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
            "ai": {
                "replicate": bool(os.environ.get("REPLICATE_API_TOKEN")),
                "stylist": True,
            },
        })

    @app.post("/api/upload")
    def upload():
        f = request.files.get("file")
        if not f or not f.filename:
            abort(400, "no file")
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED:
            abort(400, f"unsupported file type {ext}")
        song_id = uuid.uuid4().hex[:12]
        path = os.path.join(work, song_id + ext)
        f.save(path)
        from .analysis import analyze
        from .audio import SR, load

        try:
            info = analyze(load(path), SR).summary()
        except Exception as e:  # unreadable audio
            os.remove(path)
            abort(400, f"could not read audio: {e}")
        info["name"] = os.path.basename(f.filename)
        analyses[song_id] = info
        return jsonify({"id": song_id, "url": f"/files/{os.path.basename(path)}", "analysis": info})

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
                job.update(status="done", url=f"/files/{name}", summary=result.summary())
        except SystemExit as e:
            with lock:
                job.update(status="error", error=str(e))
        except Exception as e:
            traceback.print_exc()
            with lock:
                job.update(status="error", error=f"{type(e).__name__}: {e}")

    @app.post("/api/transform")
    def start_transform():
        params = request.get_json(force=True) or {}
        song_path = _song_path(str(params.get("id", "")))
        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {"status": "running", "log": [], "params": params}
        threading.Thread(target=_run, args=(job_id, song_path, params), daemon=True).start()
        return jsonify({"job": job_id})

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if not job:
            abort(404)
        with lock:
            return jsonify({k: v for k, v in job.items() if k != "params"})

    @app.get("/files/<path:name>")
    def files(name: str):
        return send_from_directory(work, os.path.basename(name))

    return app
