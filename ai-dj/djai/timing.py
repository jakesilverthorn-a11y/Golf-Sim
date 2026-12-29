"""Tighten a singer's timing: find the syllables and nudge each one toward the beat.

A ballad singer floats around the pulse. Over a steady dance beat the same freedom sounds late and
loose, so remixers move words onto the grid. Shifts are small, neighbours move together, and the
stretching happens in the gaps and held vowels between syllables, never by jumping.
"""

from __future__ import annotations

import librosa
import numpy as np

from . import warp as wp

SR, HOP = 22050, 128
LONGEST = 0.10  # seconds: the furthest a syllable may move
FASTEST, SLOWEST = 0.72, 1.4  # how much a stretch of singing may be squeezed or drawn out


def syllables(vocal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(onset times of clearly sung syllables, loudness per frame of HOP samples at SR)."""
    mono = librosa.resample(vocal.mean(axis=0), orig_sr=sr, target_sr=SR)
    level = librosa.feature.rms(y=mono, hop_length=HOP)[0]
    if len(mono) < SR or level.max() < 1e-3:
        return np.array([]), level
    env = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=HOP, fmax=6000)
    at = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, delta=0.12, wait=15)
    top = np.percentile(level, 95)
    at = np.array([i for i in at if level[i : i + 20].max() > 0.25 * top], dtype=int)
    return np.maximum(0.0, at * HOP / SR - 0.004), level


def choose_shifts(onsets: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """How far each onset should move (seconds) to land on the grid.

    Dynamic programming: beats attract more than off-beats, off-beats more than the 16ths between;
    short moves beat long ones; and syllables close together prefer to move by the same amount.
    """
    pos = np.interp(onsets, beats, np.arange(len(beats)))
    options = []
    for t, p in zip(onsets, pos):
        q = np.arange(np.floor(p * 4) - 2, np.ceil(p * 4) + 3)
        d = np.interp(q / 4, np.arange(len(beats)), beats) - t
        weight = np.where(q % 4 == 0, 0.0, np.where(q % 2 == 0, 0.3, 1.2))
        ok = np.abs(d) <= LONGEST
        d, weight = (d[ok], weight[ok]) if ok.any() else (np.zeros(1), np.zeros(1))
        options.append((d, weight + (d / 0.05) ** 2))
    total, back = options[0][1], []
    for i in range(1, len(options)):
        gap = max(onsets[i] - onsets[i - 1], 1e-3)
        change = options[i][0][:, None] - options[i - 1][0][None, :]
        ratio = (gap + change) / gap
        cost = total[None, :] + 1.5 * (change / 0.05) ** 2 * min(1.0, 0.25 / gap) + 50.0 * ((ratio < FASTEST) | (ratio > SLOWEST))
        back.append(cost.argmin(axis=1))
        total = cost.min(axis=1) + options[i][1]
    k = int(np.argmin(total))
    path = [k]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    return np.array([options[i][0][k] for i, k in enumerate(reversed(path))])


def _phrased(onsets: np.ndarray, shifts: np.ndarray, keep: float = 0.55) -> np.ndarray:
    """Move each phrase as a whole, and only partly even out the words inside it: pulling every
    syllable onto the grid sounds stiff, a phrase that starts in time and then flows does not."""
    out = np.empty_like(shifts)
    starts = np.r_[0, np.flatnonzero(np.diff(onsets) > 0.7) + 1, len(onsets)]
    for a, b in zip(starts[:-1], starts[1:]):
        whole = np.median(shifts[a:b])
        out[a:b] = whole + (1 - keep) * (shifts[a:b] - whole)
    return out


def tighten(vocal: np.ndarray, sr: int, beats: np.ndarray, strength: float) -> tuple[np.ndarray, float]:
    """Returns (the vocal, same length, with its syllables nearer the grid; typical move in seconds)."""
    length = vocal.shape[1] / sr
    on, level = syllables(vocal, sr)
    on = on[(on > max(0.15, beats[0])) & (on < min(length - 0.3, beats[-1]))]
    if strength <= 0 or len(on) < 4 or not wp.available():
        return vocal, 0.0
    move = strength * _phrased(on, choose_shifts(on, beats))
    src, dst = [0.0], [0.0]
    quiet = level < 0.06 * np.percentile(level, 95)

    def add(s, d):  # keep the map moving forward, at a speed a voice survives
        if s - src[-1] < 0.03 or s > length - 0.05:
            return
        lo, hi = (0.5, 2.0) if silent else (FASTEST, SLOWEST)
        gap = s - src[-1]
        src.append(s)
        dst.append(dst[-1] + float(np.clip(d - dst[-1], lo * gap, hi * gap)))

    last = 0.0
    edges = np.r_[on, length]
    silent = True
    for i, t in enumerate(edges):
        a, b = int((edges[i - 1] if i else 0) * SR / HOP), int(t * SR / HOP)
        rest = np.flatnonzero(quiet[a:b])  # a rest between words takes up the slack
        now = move[i] if i < len(move) else 0.0
        if len(rest) * HOP / SR > 0.12:
            s0, s1 = (a + rest[0]) * HOP / SR, (a + rest[-1]) * HOP / SR
            silent = False
            add(s0, s0 + last)
            silent = True
            add(min(s1, t - 0.02), min(s1, t - 0.02) + now)
        silent = False
        if i < len(move):
            add(t, t + now)
            last = now
    src.append(length)
    dst.append(length)
    if dst[-1] <= dst[-2]:
        return vocal, 0.0
    out = wp.warp(vocal, sr, np.array(src), np.array(dst), voice=True)
    return out, float(np.mean(np.abs(move)))
