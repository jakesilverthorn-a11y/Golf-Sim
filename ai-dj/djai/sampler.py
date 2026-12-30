"""Real instruments: single recorded notes (djai/samples, made by packaging/make_samples.py), bent to any pitch and held
for any time. The sample nearest in pitch plays; `take` 1 uses its neighbour, so a doubled part is two performances."""

from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.ndimage import map_coordinates

HERE = os.path.join(os.path.dirname(__file__), "samples")
RATE = 44100
LOUD = 0.12  # RMS of the first 0.35 s of every note, as packed


@lru_cache(maxsize=1)
def _index() -> dict:
    with open(os.path.join(HERE, "index.json")) as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _notes(name: str) -> tuple[np.ndarray, list[float], bool]:
    """(one row per recorded note, their MIDI numbers to the cent, whether the note rings on by itself)"""
    about = _index()[name]
    y = sf.read(os.path.join(HERE, f"{name}.ogg"), dtype="float32")[0] / about["scale"]
    return y[: len(about["notes"]) * about["slot"]].reshape(len(about["notes"]), about["slot"]), [n + c / 100 for n, c in zip(about["notes"], about["cents"])], about["rings"]


def play(name: str, sr: int, f: float, dur: float, bend: np.ndarray | float = 1.0, take: int = 0, release: float | None = None) -> np.ndarray:
    """One note at `f` Hz, held for `dur` seconds and let go. bend: a curve (or number) to multiply the pitch by."""
    rows, notes, rings = _notes(name)
    m = 69 + 12 * np.log2(f / 440.0)
    near = np.argsort(np.abs(np.array(notes) - m), kind="stable")
    i = int(near[min(take, len(near) - 1)])
    release = (0.12 if rings else 0.07) if release is None else release
    n = int((dur + release) * sr)
    speed = 2 ** ((m - notes[i]) / 12) * RATE / sr * np.asarray(bend, dtype=float)
    at = np.cumsum(np.broadcast_to(speed if speed.ndim == 0 or len(speed) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(speed)), speed), (n,)))
    x, size = rows[i], rows.shape[1]
    if not rings and at[-1] >= size - 1:  # held longer than it was recorded: go round the steady part
        a, b, fade = int(0.45 * size), int(0.95 * size), int(0.12 * size)
        turn = x[a:b].copy()
        w = np.linspace(0, np.pi / 2, fade)
        turn[-fade:] = turn[-fade:] * np.cos(w) + x[a - fade : a] * np.sin(w)
        x = np.concatenate([x[:a]] + [turn] * (int((at[-1] - a) / (b - a)) + 2))
    out = map_coordinates(x, [at], order=3, mode="constant", cval=0.0).astype(np.float32)
    k = min(n, max(1, int(release * sr)))
    out[n - k :] *= np.cos(np.linspace(0, np.pi / 2, k)).astype(np.float32) ** 2
    return out


def hit(note: int, sr: int, dur: float = 0.6, take: int = 0) -> np.ndarray:
    """One percussion instrument, by its General MIDI number."""
    rows, notes, _ = _notes("percussion")
    x = rows[notes.index(note)]
    at = np.arange(min(int(dur * sr), int((len(x) - 1) * sr / RATE))) * RATE / sr
    return np.interp(at, np.arange(len(x)), x).astype(np.float32)
