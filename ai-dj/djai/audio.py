"""Loading and saving audio. Audio is always a float32 array shaped (2, n_samples)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

SR = 44100


def load(path: str, sr: int = SR) -> np.ndarray:
    """Load any format ffmpeg/soundfile can read, as stereo float32 at `sr`."""
    y, _ = librosa.load(path, sr=sr, mono=False)
    return as_stereo(y)


def as_stereo(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return np.stack([y, y])
    if y.shape[0] == 1:
        return np.concatenate([y, y])
    if y.shape[0] > 2:
        return y[:2]
    return y


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=0) if y.ndim == 2 else y


def save(path: str, y: np.ndarray, sr: int = SR) -> str:
    """Save as wav/flac/ogg directly, or anything else (mp3, m4a...) through ffmpeg."""
    y = np.clip(as_stereo(y), -1.0, 1.0)
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if ext in (".wav", ".flac", ".ogg"):
        sf.write(path, y.T, sr, subtype="PCM_16" if ext == ".wav" else None)
        return path
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"ffmpeg is needed to write {ext} files; save as .wav instead")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "out.wav")
        sf.write(wav, y.T, sr, subtype="PCM_16")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", wav]
        if ext == ".mp3":
            cmd += ["-codec:a", "libmp3lame", "-b:a", "320k"]
        subprocess.run(cmd + [path], check=True)
    return path


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    """Pad with silence or trim so the last axis has length n."""
    if y.shape[-1] >= n:
        return y[..., :n]
    pad = [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])]
    return np.pad(y, pad)
