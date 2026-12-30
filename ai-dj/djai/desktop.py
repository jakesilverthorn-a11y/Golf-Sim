"""AI DJ desktop app: the DJ interface in a native window, with native open/save dialogs.

Runs the same interface as `djai serve`, but on a private local port inside its own window
(WebView2 on Windows, WebKit on macOS, GTK/Qt on Linux) instead of a browser tab.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
import threading

from . import settings

AUDIO_TYPES = "Audio files (*.mp3;*.wav;*.flac;*.ogg;*.m4a;*.aac;*.aiff;*.aif;*.opus;*.wma)"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Api:
    """Functions the page can call as `window.pywebview.api.<name>(...)`."""

    def __init__(self, workdir: str):
        self._workdir = workdir  # underscores: pywebview shows the page everything else, window and all
        self._window = None

    def _dialog(self, kind, **kw):
        import webview

        return self._window.create_file_dialog(getattr(webview.FileDialog, kind), **kw)

    def choose_song(self) -> str | None:
        paths = self._dialog("OPEN", allow_multiple=False, file_types=(AUDIO_TYPES, "All files (*.*)"))
        return paths[0] if paths else None

    def save_result(self, file_name: str, suggested: str) -> str | None:
        """Ask where to save a finished mix and copy it there. Returns the saved path."""
        from . import library

        places = (library.folder(), self._workdir)
        src = next((p for d in places if os.path.isfile(p := os.path.join(d, os.path.basename(file_name)))), "")
        if not os.path.isfile(src):
            return None
        out_dir = settings.status()["output_dir"]
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:  # a USB stick that is no longer there
            out_dir = str(settings.default_output_dir())
            os.makedirs(out_dir, exist_ok=True)
        safe = "".join(c for c in suggested if c not in '<>:"/\\|?*').strip() or "mix.mp3"
        ext = os.path.splitext(safe)[1].lower()
        if ext not in (".mp3", ".wav", ".flac"):
            safe += ".mp3"
        dest = self._dialog("SAVE", directory=out_dir, save_filename=safe)
        if not dest:
            return None
        dest = dest[0] if isinstance(dest, (list, tuple)) else dest
        src_ext = os.path.splitext(src)[1].lower()
        dest_ext = os.path.splitext(dest)[1].lower()
        if dest_ext not in (".mp3", ".wav", ".flac"):
            dest, dest_ext = dest + src_ext, src_ext
        if dest_ext == src_ext:
            shutil.copyfile(src, dest)
        else:  # e.g. rendered as WAV, saved as MP3
            from .audio import load, save

            save(dest, load(src))
        settings.save({"output_dir": os.path.dirname(dest)})
        return dest

    def choose_folder(self) -> str | None:
        paths = self._dialog("FOLDER", directory=settings.status()["output_dir"])
        if paths:
            settings.save({"output_dir": paths[0]})
            return paths[0]
        return None

    def reveal(self, path: str) -> None:
        """Show a saved file in Explorer / Finder / the file manager."""
        import subprocess

        if not os.path.exists(path):
            return
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])


def _serve(app, port: int) -> None:
    import logging

    from werkzeug.serving import make_server

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    make_server("127.0.0.1", port, app, threaded=True).serve_forever()


def _log_to_file() -> None:
    """Keep problems in a small file: the app has no console window to show them in."""
    import logging
    from logging.handlers import RotatingFileHandler

    try:
        settings.config_dir().mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(settings.config_dir() / "ai-dj.log", maxBytes=500_000, backupCount=1, encoding="utf-8")
    except OSError:
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger("djai").addHandler(handler)


def self_test() -> int:
    """Headless check that a packaged build has everything it needs (used by the build pipeline)."""
    import numpy as np

    from .audio import SR, ffmpeg_exe, load, save
    from .genres import GENRES
    from .pipeline import TransformOptions, transform

    tmp = tempfile.mkdtemp(prefix="ai-dj-selftest-")
    t = np.arange(SR * 6) / SR
    tone = 0.3 * np.sin(2 * np.pi * 196 * t) * (0.6 + 0.4 * (np.sin(2 * np.pi * 100 / 60 * t) > 0))
    src = os.path.join(tmp, "in.mp3")
    save(src, np.stack([tone, tone]).astype(np.float32))
    y = load(src)
    from .voice import VoiceOptions

    res = transform(y, SR, TransformOptions(genre=GENRES["country"], tempo=1.1))
    # the voice changer (pitch tracking), stem splitter, remix types and effects
    extra = transform(y, SR, TransformOptions(genre=GENRES["trap"], mode="nightcore", effects=["phaser=0.5"],
                                              voice=VoiceOptions(preset="robot", autotune=0.8, harmony="third")))
    assert np.isfinite(extra.audio).all()
    out = os.path.join(tmp, "out.mp3")
    save(out, res.audio, res.sr)
    from faster_whisper.vad import get_speech_timestamps  # the lyric listener, with the data file it needs

    get_speech_timestamps(np.zeros(16000, dtype=np.float32))
    print(f"ffmpeg: {ffmpeg_exe()}")
    print(f"self-test ok: {res.final.bpm:.1f} BPM, {os.path.getsize(out)} bytes written")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv:
        return self_test()

    import webview

    from .web import create_app

    _log_to_file()

    workdir = tempfile.mkdtemp(prefix="ai-dj-")
    app = create_app(workdir, desktop=True)
    port = _free_port()
    threading.Thread(target=_serve, args=(app, port), daemon=True).start()

    api = Api(workdir)
    api._window = webview.create_window(
        "AI DJ", f"http://127.0.0.1:{port}/", js_api=api,
        width=1180, height=860, min_size=(760, 560), background_color="#0f1115",
    )
    # Windows only accepts .ico window icons (a PNG crashes the window at startup)
    icon = os.path.join(os.path.dirname(__file__), "static", "icon.ico" if sys.platform == "win32" else "icon.png")
    try:
        webview.start(private_mode=False, icon=icon if os.path.exists(icon) else None)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
