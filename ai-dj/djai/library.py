"""Finished remixes, presets and the last settings, kept on this computer between sessions."""

from __future__ import annotations

import json
import os
import re
import time

from . import settings

KEPT = 30  # remixes; an MP3 is about 8 MB


def folder() -> str:
    path = os.path.join(settings.config_dir(), "remixes")
    os.makedirs(path, exist_ok=True)
    return path


def _write(path: str, data) -> None:
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _read(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, type(default)) else default
    except (OSError, ValueError):
        return default


def add(remix: dict) -> None:
    """remix: {"id", "file", ...}; its audio must already be in folder(). Forgets the oldest beyond KEPT."""
    _write(os.path.join(folder(), f"{remix['id']}.json"), {**remix, "made": time.time()})
    for old in remixes()[KEPT:]:
        remove(old["id"])
    _sweep()


def _sweep() -> None:
    """Audio nobody can see any more: a save that broke off. Not the newest files, one may be being written."""
    names = os.listdir(folder())
    known = {n[:-5] for n in names if n.endswith(".json")}
    for n in names:
        path = os.path.join(folder(), n)
        try:
            if re.fullmatch(r"[0-9a-f]{6,32}\.(mp3|wav|flac)", n) and n.split(".")[0] not in known and time.time() - os.path.getmtime(path) > 3600:
                os.remove(path)
        except OSError:
            pass


def remixes() -> list[dict]:
    """Newest first; only those whose audio is still there."""
    found = [_read(os.path.join(folder(), n), {}) for n in os.listdir(folder()) if n.endswith(".json")]
    found = [r for r in found if r.get("id") and os.path.isfile(os.path.join(folder(), os.path.basename(str(r.get("file")))))]
    return sorted(found, key=lambda r: r.get("made", 0), reverse=True)


def remove(remix_id: str) -> bool:
    if not re.fullmatch(r"[0-9a-f]{6,32}", remix_id):
        return False
    mine = sorted((n for n in os.listdir(folder()) if n.split(".")[0] == remix_id), key=lambda n: n.endswith(".json"))
    for n in mine:  # the audio first: as long as that is there, so is the remix
        try:
            os.remove(os.path.join(folder(), n))
        except OSError:  # Windows will not delete a file that is playing
            return False
    return True


def _presets_path() -> str:
    return os.path.join(settings.config_dir(), "presets.json")


def presets() -> dict:
    """{"presets": {name: settings}, "last": settings}"""
    data = _read(_presets_path(), {})
    return {k: data[k] if isinstance(data.get(k), dict) else {} for k in ("presets", "last")}


def save_presets(data: dict) -> dict:
    """Replace the presets and/or the last-used settings."""
    now = presets()
    now.update({k: v for k, v in data.items() if k in now and isinstance(v, dict)})
    os.makedirs(settings.config_dir(), exist_ok=True)
    _write(_presets_path(), now)
    return now
