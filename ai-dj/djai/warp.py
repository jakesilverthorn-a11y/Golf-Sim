"""Beat-accurate time-stretching: bend a performance onto a perfectly steady grid.

Every stem of a song goes through the *same* time map, so singer, band and new parts all
move together and stay together.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import effects as fx
from .audio import fit_length

PIECE, MARGIN = 15.0, 0.3  # seconds


def available() -> bool:
    try:
        import pedalboard  # noqa: F401
    except Exception:
        return False
    return True


def time_map(src: np.ndarray, dst: np.ndarray, src_len: float) -> tuple[np.ndarray, np.ndarray]:
    """Extend matching beat times (source -> target) to cover the whole recording, both ends."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    r0 = (dst[1] - dst[0]) / (src[1] - src[0])
    r1 = (dst[-1] - dst[-2]) / (src[-1] - src[-2])
    if src[0] > 1e-6:
        src, dst = np.r_[0.0, src], np.r_[dst[0] - src[0] * r0, dst]
    if src[-1] < src_len:
        dst = np.r_[dst, dst[-1] + (src_len - src[-1]) * r1]
        src = np.r_[src, src_len]
    return src, dst


def warp(y: np.ndarray, sr: int, src: np.ndarray, dst: np.ndarray, semitones: float = 0.0,
         keep_formants: bool = False, voice: bool = False) -> np.ndarray:
    """Stretch y so that time src[i] lands at dst[i] (seconds; dst[0] becomes the start of the output)."""
    n_out = int(round((dst[-1] - dst[0]) * sr))
    n_in = y.shape[1]
    if not available():
        rate = (src[-1] - src[0]) / (dst[-1] - dst[0])
        return fit_length(fx.stretch_and_shift(y, sr, rate, semitones, formant=0 if keep_formants else None, smooth=voice), n_out)
    from pedalboard import time_stretch

    speed = np.diff(src) / np.diff(dst)
    if abs(speed - 1).max() < 1e-4 and abs(semitones) < 1e-4:
        return fit_length(y, n_out)
    dst = np.asarray(dst, float) - dst[0]
    src = np.asarray(src, float)
    y = np.ascontiguousarray(y, dtype=np.float32)

    def piece(t0: float, t1: float) -> np.ndarray:
        """Stretch source seconds t0..t1. The stretcher reads the speed once per 1024-sample
        block, so give each block exactly the length the time map asks for."""
        i0, i1 = int(t0 * sr), min(n_in, int(t1 * sr))
        block = 1024
        edges = np.r_[np.arange(i0, i1, block), i1]
        target = np.interp(edges / sr, src, dst) * sr
        per_block = np.diff(edges) / np.maximum(np.diff(target), 1.0)
        out = time_stretch(y[:, i0:i1], sr, stretch_factor=np.repeat(per_block, np.diff(edges)).astype(np.float64),
                           pitch_shift_in_semitones=float(semitones), high_quality=True,
                           transient_mode="mixed" if voice else "crisp", preserve_formants=bool(keep_formants))
        return np.asarray(out, dtype=np.float32)

    # Work in overlapping pieces: small timing errors never get the chance to add up, it runs on
    # all cores, and the stretcher (whose cost grows with the square of the length) stays quick.
    # Joins sit just before a beat so a cross-fade never lands on a hit.
    length = n_in / sr
    cuts = [0.0]
    for t in src[1:-1]:
        if t - cuts[-1] >= PIECE and length - t > PIECE / 2:
            cuts.append(float(t) - 0.09)
    cuts.append(length)
    spans = [(max(0.0, a - (MARGIN if i else 0)), min(length, b + MARGIN)) for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))]
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2))) as pool:
        pieces = list(pool.map(lambda s: piece(*s), spans))
    out = np.zeros((2, n_out), dtype=np.float32)
    f = int(0.03 * sr)
    rise = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
    for i, ((s0, _), x) in enumerate(zip(spans, pieces)):
        at = int(np.interp(s0, src, dst) * sr)
        on = int(np.interp(cuts[i], src, dst) * sr) if i else 0
        off = int(np.interp(cuts[i + 1], src, dst) * sr) + f if i + 1 < len(pieces) else n_out
        env = np.zeros(x.shape[1], dtype=np.float32)
        a, b = max(0, on - at), min(x.shape[1], off - at)
        env[a:b] = 1
        if i:
            env[a : a + f] = rise[: len(env[a : a + f])]
        if i + 1 < len(pieces) and b - a > f:
            env[b - f : b] = rise[::-1]
        m = min(x.shape[1], n_out - at)
        out[:, at : at + m] += (x * env)[:, :m]
    return out
