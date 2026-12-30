"""Loading and saving audio. Audio is always a float32 array shaped (2, n_samples)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import librosa
import numpy as np
import soundfile as sf

SR = 44100

_FFMPEG: str | None = None


def ffmpeg_exe() -> str | None:
    """Path to ffmpeg: the one on PATH, else the copy bundled by the imageio-ffmpeg package."""
    global _FFMPEG
    if _FFMPEG is None:
        _FFMPEG = shutil.which("ffmpeg") or ""
        if not _FFMPEG:
            try:
                import imageio_ffmpeg

                _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                _FFMPEG = ""
    return _FFMPEG or None


def run_ffmpeg(args: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    """Run ffmpeg without flashing a console window on Windows."""
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg not found")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    return subprocess.run([exe, *args], check=not capture, capture_output=capture, text=capture, creationflags=flags)


def load(path: str, sr: int = SR) -> np.ndarray:
    """Load any format soundfile or ffmpeg can read, as stereo float32 at `sr`."""
    try:
        y, _ = librosa.load(path, sr=sr, mono=False)
        return as_stereo(y)
    except Exception:
        exe = ffmpeg_exe()
        if not exe:
            raise
    # Formats libsndfile can't read (m4a, aac, opus...): decode with ffmpeg.
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "decoded.wav")
        run_ffmpeg(["-y", "-loglevel", "error", "-i", path, "-ac", "2", "-ar", str(sr), "-c:a", "pcm_f32le", wav])
        y, _ = sf.read(wav, dtype="float32", always_2d=True)
    return as_stereo(y.T)


def as_stereo(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return np.stack([y, y])
    if y.shape[0] == 1:
        return np.concatenate([y, y])
    if y.shape[0] > 2:
        return _fold(y)
    return y


def _fold(y: np.ndarray) -> np.ndarray:
    """Surround sound to stereo. The singer is usually in the centre speaker, so that one goes to both sides."""
    left, right = y[0].copy(), y[1].copy()
    rest = {3: "C", 4: "LR", 5: "CLR", 6: "C-LR", 7: "C-MLR", 8: "C-LRLR"}.get(y.shape[0], "")  # the order in WAV and FLAC files
    for x, where in zip(y[2:], rest):
        if where in "CML":
            left += 0.707 * x
        if where in "CMR":
            right += 0.707 * x
    out = np.stack([left, right])
    return out / max(1.0, float(np.abs(out).max()))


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
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError(f"ffmpeg is needed to write {ext} files; save as .wav instead")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "out.wav")
        sf.write(wav, y.T, sr, subtype="PCM_16")
        cmd = ["-y", "-loglevel", "error", "-i", wav]
        if ext == ".mp3":
            cmd += ["-codec:a", "libmp3lame", "-b:a", "320k"]
        run_ffmpeg(cmd + [path])
    return path


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    """Pad with silence or trim so the last axis has length n."""
    if y.shape[-1] >= n:
        return y[..., :n]
    pad = [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])]
    return np.pad(y, pad)
