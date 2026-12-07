"""Audio effects. Every function takes and returns stereo float32 arrays shaped (2, n)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from .audio import as_stereo

_RUBBERBAND: bool | None = None


def _has_rubberband() -> bool:
    global _RUBBERBAND
    if _RUBBERBAND is None:
        _RUBBERBAND = False
        if shutil.which("ffmpeg"):
            out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
            _RUBBERBAND = " rubberband " in out
    return _RUBBERBAND


# ---------------------------------------------------------------- tempo & pitch

def stretch_and_shift(y: np.ndarray, sr: int, rate: float = 1.0, semitones: float = 0.0) -> np.ndarray:
    """Change tempo by `rate` (1.1 = 10% faster) and pitch by `semitones`, independently.

    Uses Rubber Band through ffmpeg when available (much cleaner on drums), otherwise
    librosa's phase vocoder.
    """
    if abs(rate - 1.0) < 1e-4 and abs(semitones) < 1e-4:
        return y
    if _has_rubberband():
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
            sf.write(src, y.T, sr, subtype="FLOAT")
            filt = f"rubberband=tempo={rate:.6f}:pitch={2 ** (semitones / 12):.6f}:transients=crisp:pitchq=quality"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", filt, dst], check=True)
            out, _ = sf.read(dst, dtype="float32", always_2d=True)
            return as_stereo(out.T)
    chans = []
    for ch in y:
        if abs(semitones) > 1e-4:
            ch = librosa.effects.pitch_shift(ch, sr=sr, n_steps=semitones)
        if abs(rate - 1.0) > 1e-4:
            ch = librosa.effects.time_stretch(ch, rate=rate)
        chans.append(ch)
    return np.stack(chans).astype(np.float32)


def split_harmonic_percussive(y: np.ndarray, margin: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Separate sustained parts (vocals, chords) from hits (drums). Returns (harmonic, percussive)."""
    h, p = [], []
    for ch in y:
        stft = librosa.stft(ch)
        hs, ps = librosa.decompose.hpss(stft, margin=margin)
        h.append(librosa.istft(hs, length=len(ch)))
        p.append(librosa.istft(ps, length=len(ch)))
    return np.stack(h).astype(np.float32), np.stack(p).astype(np.float32)


# ---------------------------------------------------------------- filters / EQ

def _sos_filter(y: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return signal.sosfilt(sos, y, axis=-1).astype(np.float32)


def highpass(y: np.ndarray, sr: int, freq: float = 120.0, order: int = 4) -> np.ndarray:
    return _sos_filter(y, signal.butter(order, freq, "highpass", fs=sr, output="sos"))


def lowpass(y: np.ndarray, sr: int, freq: float = 4000.0, order: int = 4) -> np.ndarray:
    return _sos_filter(y, signal.butter(order, min(freq, sr / 2 - 100), "lowpass", fs=sr, output="sos"))


def bandpass(y: np.ndarray, sr: int, low: float, high: float, order: int = 2) -> np.ndarray:
    return _sos_filter(y, signal.butter(order, [low, min(high, sr / 2 - 100)], "bandpass", fs=sr, output="sos"))


def _biquad(kind: str, sr: int, freq: float, gain_db: float, q: float = 0.707) -> tuple[np.ndarray, np.ndarray]:
    """RBJ audio-EQ-cookbook shelf / peaking filters."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * a, -2 * cw, 1 - alpha * a]
        den = [1 + alpha / a, -2 * cw, 1 - alpha / a]
    else:
        sa = 2 * np.sqrt(a) * alpha
        if kind == "lowshelf":
            b = [a * ((a + 1) - (a - 1) * cw + sa), 2 * a * ((a - 1) - (a + 1) * cw), a * ((a + 1) - (a - 1) * cw - sa)]
            den = [(a + 1) + (a - 1) * cw + sa, -2 * ((a - 1) + (a + 1) * cw), (a + 1) + (a - 1) * cw - sa]
        else:  # highshelf
            b = [a * ((a + 1) + (a - 1) * cw + sa), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - sa)]
            den = [(a + 1) - (a - 1) * cw + sa, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - sa]
    return np.array(b) / den[0], np.array(den) / den[0]


def eq(y: np.ndarray, sr: int, low_db: float = 0.0, mid_db: float = 0.0, high_db: float = 0.0,
       low_freq: float = 150.0, mid_freq: float = 1000.0, high_freq: float = 6000.0) -> np.ndarray:
    """Three-band DJ-style EQ (low shelf, mid peak, high shelf) in dB."""
    out = y
    for kind, f, g in (("lowshelf", low_freq, low_db), ("peak", mid_freq, mid_db), ("highshelf", high_freq, high_db)):
        if abs(g) > 0.01:
            b, a = _biquad(kind, sr, f, g, q=0.9 if kind == "peak" else 0.707)
            out = signal.lfilter(b, a, out, axis=-1)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------- space & time

def reverb(y: np.ndarray, sr: int, size: float = 1.6, mix: float = 0.2, predelay: float = 0.02, damp: float = 6000.0) -> np.ndarray:
    """Convolution reverb with a synthetic decaying-noise impulse (decorrelated per channel)."""
    if mix <= 0:
        return y
    n = int(size * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)
    env = np.exp(-6.9 * t / size)  # -60 dB at `size` seconds
    pre = int(predelay * sr)
    wet = []
    for ch in range(2):
        ir = rng.standard_normal(n) * env
        ir = signal.sosfilt(signal.butter(2, damp, "lowpass", fs=sr, output="sos"), ir)
        ir = np.concatenate([np.zeros(pre), ir])
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        wet.append(signal.fftconvolve(y[ch], ir)[: y.shape[1]])
    wet = np.stack(wet).astype(np.float32)
    return (1 - mix) * y + mix * wet


def delay(y: np.ndarray, sr: int, seconds: float, feedback: float = 0.35, mix: float = 0.25, pingpong: bool = True) -> np.ndarray:
    """Feedback echo; pass a beat-synced time (e.g. a dotted eighth) for the classic DJ delay."""
    d = max(1, int(seconds * sr))
    wet = np.zeros_like(y)
    tap = y.copy()
    gain = 1.0
    for i in range(1, 8):
        gain *= feedback if i > 1 else 1.0
        if gain < 0.02:
            break
        shifted = np.zeros_like(y)
        if d * i < y.shape[1]:
            shifted[:, d * i :] = tap[:, : -d * i]
        if pingpong:
            shifted[(i + 1) % 2] *= 0.35
        wet += gain * shifted
    wet = lowpass(wet, sr, 5000, order=2)
    return y + mix * wet


def sidechain(y: np.ndarray, sr: int, hit_times: np.ndarray, depth: float = 0.6, release: float = 0.18) -> np.ndarray:
    """EDM 'pumping': duck the signal at each kick and let it swell back."""
    env = np.ones(y.shape[1], dtype=np.float32)
    rel = int(release * sr)
    curve = 1 - depth * (1 - np.linspace(0, 1, rel) ** 0.6)
    attack = int(0.004 * sr)
    for t in hit_times:
        i = int(t * sr)
        if i >= len(env):
            break
        s = max(0, i - attack)
        env[s:i] = np.minimum(env[s:i], np.linspace(1, 1 - depth, i - s))
        end = min(len(env), i + rel)
        env[i:end] = np.minimum(env[i:end], curve[: end - i])
    return y * env


# ---------------------------------------------------------------- colour

def saturate(y: np.ndarray, drive: float = 2.0, mix: float = 1.0) -> np.ndarray:
    wet = np.tanh(drive * y) / np.tanh(drive)
    return (1 - mix) * y + mix * wet.astype(np.float32)


def bitcrush(y: np.ndarray, sr: int, bits: int = 12, target_sr: int = 22050) -> np.ndarray:
    step = max(1, sr // target_sr)
    held = np.repeat(y[:, ::step], step, axis=1)[:, : y.shape[1]]
    q = 2 ** (bits - 1)
    return (np.round(held * q) / q).astype(np.float32)


def vinyl(y: np.ndarray, sr: int, amount: float = 0.5, wow: float = 0.5) -> np.ndarray:
    """Lo-fi record feel: crackle, hiss and slow pitch wobble."""
    n = y.shape[1]
    rng = np.random.default_rng(3)
    # wow & flutter: read the signal through a slowly wandering time offset
    t = np.arange(n)
    wobble = wow * 0.0009 * sr * (np.sin(2 * np.pi * 0.55 * t / sr) + 0.3 * np.sin(2 * np.pi * 5.3 * t / sr))
    idx = np.clip(t + wobble, 0, n - 1)
    y = np.stack([np.interp(idx, t, ch) for ch in y]).astype(np.float32)
    crackle = np.zeros(n, dtype=np.float32)
    pops = rng.choice(n, size=max(1, int(n / sr * 14 * amount)), replace=False)
    crackle[pops] = rng.uniform(-1, 1, len(pops)) * 0.35
    crackle = signal.lfilter([1, -0.6], [1], crackle).astype(np.float32)
    hiss = lowpass(rng.standard_normal((2, n)).astype(np.float32), sr, 7000, order=2) * 0.004
    return y + amount * (crackle + hiss)


def stereo_width(y: np.ndarray, width: float = 1.3) -> np.ndarray:
    mid = (y[0] + y[1]) / 2
    side = (y[0] - y[1]) / 2 * width
    return np.stack([mid + side, mid - side]).astype(np.float32)


def filter_sweep(y: np.ndarray, sr: int, start_hz: float = 300.0, end_hz: float = 18000.0, block: int = 2048) -> np.ndarray:
    """Exponential low-pass sweep across the whole clip (a build-up / intro effect)."""
    n = y.shape[1]
    out = np.zeros_like(y)
    blocks = int(np.ceil(n / block))
    zi = None
    for b in range(blocks):
        f = start_hz * (end_hz / start_hz) ** (b / max(1, blocks - 1))
        sos = signal.butter(2, min(f, sr / 2 - 100), "lowpass", fs=sr, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, 2))
        seg = y[:, b * block : (b + 1) * block]
        res, zi = signal.sosfilt(sos, seg, axis=-1, zi=zi)
        out[:, b * block : (b + 1) * block] = res
    return out


# ---------------------------------------------------------------- dynamics / master

def fade(y: np.ndarray, sr: int, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    y = y.copy()
    if fade_in > 0:
        k = min(y.shape[1], int(fade_in * sr))
        y[:, :k] *= np.linspace(0, 1, k)
    if fade_out > 0:
        k = min(y.shape[1], int(fade_out * sr))
        y[:, -k:] *= np.linspace(1, 0, k)
    return y


def compress(y: np.ndarray, sr: int, threshold_db: float = -18.0, ratio: float = 3.0, attack: float = 0.01, release: float = 0.15) -> np.ndarray:
    """Feed-forward RMS compressor with linked stereo detection."""
    level = np.sqrt(np.mean(y ** 2, axis=0) + 1e-12)
    hop = 256
    frames = level[: len(level) // hop * hop].reshape(-1, hop).max(axis=1) if len(level) >= hop else level[:1]
    db = 20 * np.log10(frames + 1e-9)
    over = np.maximum(0, db - threshold_db)
    target = -over * (1 - 1 / ratio)
    ga, gr = np.exp(-hop / (attack * sr)), np.exp(-hop / (release * sr))
    g, gains = 0.0, np.empty_like(target)
    for i, tgt in enumerate(target):
        coef = ga if tgt < g else gr
        g = coef * g + (1 - coef) * tgt
        gains[i] = g
    n = y.shape[1]
    gain = np.repeat(10 ** (gains / 20), hop)
    if len(gain) < n:
        gain = np.concatenate([gain, np.full(n - len(gain), gain[-1])])
    gain = gain[:n]
    makeup = 10 ** (-threshold_db * (1 - 1 / ratio) / 40)  # half the max reduction back
    return (y * gain * makeup).astype(np.float32)


def master(y: np.ndarray, sr: int, target_rms_db: float = -14.0, ceiling: float = 0.97) -> np.ndarray:
    """Glue-compress, level to a target loudness, then soft-limit under `ceiling`."""
    y = compress(y, sr, threshold_db=-20, ratio=2.0)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (target_rms_db / 20) / rms)
    # soft knee limiter: linear below 0.7*ceiling, tanh above
    knee = 0.7 * ceiling
    mag = np.abs(y)
    over = mag > knee
    y = y.copy()
    y[over] = np.sign(y[over]) * (knee + (ceiling - knee) * np.tanh((mag[over] - knee) / (ceiling - knee)))
    return y.astype(np.float32)


def pan(y_mono: np.ndarray, position: float) -> np.ndarray:
    """Equal-power pan a mono signal: -1 = left, 0 = centre, 1 = right."""
    angle = (position + 1) * np.pi / 4
    return np.stack([np.cos(angle) * y_mono, np.sin(angle) * y_mono]).astype(np.float32)
