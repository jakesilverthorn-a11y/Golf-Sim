"""User settings for the desktop app: API keys and output folder, saved in the user's config folder.

Keys are stored in a file only this user can read, and are applied as environment
variables so the Anthropic and Replicate clients pick them up.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

KEYS = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "replicate_api_token": "REPLICATE_API_TOKEN",
}


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "AI DJ"


def default_output_dir() -> Path:
    music = Path.home() / "Music"
    return (music if music.exists() else Path.home()) / "AI DJ"


def _path() -> Path:
    return config_dir() / "settings.json"


def load() -> dict:
    try:
        return json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(values: dict) -> dict:
    """Merge `values` into the saved settings. An empty string clears a key."""
    data = load()
    for k, v in values.items():
        if k not in KEYS and k != "output_dir":
            continue
        v = (v or "").strip()
        if v:
            data[k] = v
        else:
            old = data.pop(k, None)
            env = KEYS.get(k)
            if env and old and os.environ.get(env) == old:
                del os.environ[env]
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    apply(data)
    return data


def apply(data: dict | None = None) -> None:
    """Export saved keys as environment variables (saved values win over stale ones)."""
    data = load() if data is None else data
    for k, env in KEYS.items():
        if data.get(k):
            os.environ[env] = data[k]


def status() -> dict:
    """What is configured, without revealing any key."""
    data = load()
    return {
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "replicate": bool(os.environ.get("REPLICATE_API_TOKEN")),
        "output_dir": data.get("output_dir") or str(default_output_dir()),
    }
