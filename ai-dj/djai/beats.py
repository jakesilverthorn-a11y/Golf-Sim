"""Beat and downbeat tracking with the "Beat This!" network (CPJKU, ISMIR 2024)."""

from __future__ import annotations

import librosa
import numpy as np

from . import models

SR, HOP, N_FFT, FPS = 22050, 441, 1024, 50
CHUNK, BORDER = 1500, 6


def _logits(mono: np.ndarray, say=None) -> tuple[np.ndarray, np.ndarray]:
    mag = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP, pad_mode="reflect")) / np.sqrt(N_FFT)
    mel = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=128, fmin=30, fmax=11000, htk=False, norm=None)
    spec = np.log1p(1000 * mel @ mag).T.astype(np.float32)
    n = len(spec)
    starts = np.arange(-BORDER, n - BORDER, CHUNK - 2 * BORDER)
    if n > CHUNK - 2 * BORDER:
        starts[-1] = n - (CHUNK - BORDER)
    sess = models.session("beats", say)
    beat, down = np.full(n, -1000.0), np.full(n, -1000.0)
    for s in starts[::-1]:
        part = spec[max(s, 0) : min(s + CHUNK, n)]
        part = np.pad(part, ((max(0, -s), max(0, min(BORDER, s + CHUNK - n))), (0, 0)))
        b, d = sess.run(["beat", "downbeat"], {"input_spectrogram": part[None]})
        b, d = b[0][BORDER:-BORDER], d[0][BORDER:-BORDER]
        beat[s + BORDER : s + BORDER + len(b)] = b
        down[s + BORDER : s + BORDER + len(d)] = d
    return beat, down


def track(y_mono: np.ndarray, sr: int, say=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns beat times, downbeat times, and the raw per-frame beat and downbeat scores (50 fps)."""
    if sr != SR:
        y_mono = librosa.resample(y_mono, orig_sr=sr, target_sr=SR)
    beat, down = _logits(y_mono, say)

    def peaks(x):
        p = [i for i in range(1, len(x) - 1) if x[i] > 0 and x[i] == x[max(0, i - 3) : i + 4].max()]
        out = []
        for i in p:
            if out and i - round(out[-1]) <= 3:
                continue
            a, b, c = x[i - 1 : i + 2]  # parabolic refinement: finer than the 20 ms frames
            den = a - 2 * b + c
            out.append(i + (0.5 * (a - c) / den if den < -1e-6 else 0.0))
        return np.array(out) / FPS

    b, d = peaks(beat), peaks(down)
    if len(b):
        d = np.unique([b[np.argmin(np.abs(b - t))] for t in d])
    return b, d, beat, down
