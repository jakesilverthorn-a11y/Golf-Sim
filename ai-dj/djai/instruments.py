"""Synthesised instruments and a step sequencer that locks them to a song's beat grid.

Everything is generated from scratch (no samples), so it ships with no assets and every
sound is tuned to the song's own chords.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

from .analysis import Analysis, Chord


# ---------------------------------------------------------------- helpers


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _env(n: int, sr: int, attack: float, decay: float, sustain: float = 0.0, release: float = 0.02) -> np.ndarray:
    """ADSR envelope stretched over exactly n samples (release happens at the end)."""
    a = max(1, int(attack * sr))
    d = max(1, int(decay * sr))
    r = max(1, int(release * sr))
    env = np.full(n, sustain, dtype=np.float32)
    env[: min(a, n)] = np.linspace(0, 1, a)[: min(a, n)]
    if a < n:
        k = min(d, n - a)
        env[a : a + k] = (sustain + (1 - sustain) * np.exp(-5 * np.arange(d) / d))[:k]
    if n > r:
        env[-r:] *= np.linspace(1, 0, r)
    return env


def _noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, n).astype(np.float32)


def _filt(x: np.ndarray, sr: int, kind: str, freq, order: int = 2) -> np.ndarray:
    if kind == "bandpass":
        freq = [freq[0], min(freq[1], sr / 2 - 200)]
    else:
        freq = min(freq, sr / 2 - 200)
    return signal.sosfilt(signal.butter(order, freq, kind, fs=sr, output="sos"), x).astype(np.float32)


def _saw(freq: float, n: int, sr: int, phase: float = 0.0) -> np.ndarray:
    """Band-limited-ish sawtooth (additive, harmonics under Nyquist)."""
    t = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float32)
    k_max = int((sr / 2) // freq)
    for k in range(1, min(k_max, 40) + 1):
        out += (np.sin(2 * np.pi * k * freq * t + phase * k) / k).astype(np.float32)
    return out * (2 / np.pi)


def _karplus(freq: float, n: int, sr: int, decay: float = 0.996, brightness: float = 0.5, seed: int = 1) -> np.ndarray:
    """Karplus-Strong plucked string, implemented as one IIR filter (fast)."""
    period = max(2, int(round(sr / freq)))
    burst = _noise(period, seed)
    burst = _filt(burst, sr, "lowpass", 1500 + brightness * 9000, order=1)
    burst -= burst.mean()
    x = np.zeros(n, dtype=np.float32)
    x[: min(period, n)] = burst[: min(period, n)]
    a = np.zeros(period + 2)
    a[0] = 1.0
    a[period] = -decay * 0.5
    a[period + 1] = -decay * 0.5
    return signal.lfilter([1.0], a, x).astype(np.float32)


# ---------------------------------------------------------------- voices
# Each voice: (sr, freqs, dur) -> mono signal. Drums ignore freqs.


def kick(sr, freqs, dur):
    n = int(max(dur, 0.35) * sr)
    t = np.arange(n) / sr
    f = 45 + 110 * np.exp(-t * 28)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 7)
    click = _filt(_noise(n, 11), sr, "highpass", 2500) * np.exp(-t * 300) * 0.25
    return (body + click).astype(np.float32)


def clubkick(sr, freqs, dur):
    """Festival kick: a hard knock on top, a fast pitch drop, and a short solid body that leaves room for the bass."""
    n = int(0.34 * sr)
    t = np.arange(n) / sr
    f = 49 + 32 * np.exp(-t * 11) + 150 * np.exp(-t * 42) + 900 * np.exp(-t * 260)  # half its weight above 60 Hz: punch
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 7.0) * np.clip((0.33 - t) / 0.08, 0, 1)
    click = _filt(_noise(n, 12), sr, "bandpass", (2500, 9000)) * np.exp(-t * 190) * 0.45
    return (np.tanh(2.0 * body) * 0.95 + click).astype(np.float32)


def kick808(sr, freqs, dur):
    """Long tuned 808 sub-kick: glides into the bar's root note."""
    root = freqs[0] if freqs else 50.0
    while root > 65:
        root /= 2
    n = int(max(dur, 0.25) * sr)
    t = np.arange(n) / sr
    f = root + root * 2.5 * np.exp(-t * 35)
    x = np.sin(2 * np.pi * np.cumsum(f) / sr)
    x = np.tanh(2.2 * x) * _env(n, sr, 0.002, dur * 0.9, 0.3, 0.05)
    return x.astype(np.float32)


def snare(sr, freqs, dur):
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    tone = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30) * 0.5
    rattle = _filt(_noise(n, 5), sr, "bandpass", (1500, 9000)) * np.exp(-t * 18)
    return (tone + rattle).astype(np.float32)


def clap(sr, freqs, dur):
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    env = np.zeros(n)
    for off in (0.0, 0.011, 0.022):
        i = int(off * sr)
        env[i:] += np.exp(-(t[: n - i]) * 90) * (0.7 if off < 0.02 else 1.0)
    env += np.exp(-t * 14) * 0.35
    return (_filt(_noise(n, 9), sr, "bandpass", (900, 5000)) * env).astype(np.float32)


def snap(sr, freqs, dur):
    """Finger snap: a short woody click with a small room behind it."""
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    x = _filt(_noise(n, 31), sr, "bandpass", (1300, 3600)) * (np.exp(-t * 130) * 1.6 + np.exp(-t * 22) * 0.18)
    x += (np.sin(2 * np.pi * 1850 * t) + 0.5 * np.sin(2 * np.pi * 2600 * t)) * np.exp(-t * 170) * 0.5
    return (x * _env(n, sr, 0.001, 1.0, 1.0, 0.02)).astype(np.float32)


def rim(sr, freqs, dur):
    n = int(0.08 * sr)
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * 1700 * t) + 0.6 * np.sin(2 * np.pi * 820 * t)
    return (x * np.exp(-t * 90) * 0.7).astype(np.float32)


def hat(sr, freqs, dur):
    n = int(0.06 * sr)
    t = np.arange(n) / sr
    return (_filt(_noise(n, 21), sr, "highpass", 7000, order=4) * np.exp(-t * 70)).astype(np.float32)


def openhat(sr, freqs, dur):
    n = int(min(max(dur, 0.15), 0.45) * sr)
    t = np.arange(n) / sr
    return (_filt(_noise(n, 22), sr, "highpass", 6000, order=4) * np.exp(-t * 9) * 0.8).astype(np.float32)


def ride(sr, freqs, dur):
    """Bright ride cymbal: the shimmer that lifts the second half of a drop."""
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    ping = sum(np.sin(2 * np.pi * f * t + f) for f in (4180, 5290, 6710, 8230)) / 4
    return ((_filt(_noise(n, 23), sr, "highpass", 7000, order=4) * 0.7 + ping * 0.25) * np.exp(-t * 14) * 0.7).astype(np.float32)


def shaker(sr, freqs, dur):
    n = int(0.09 * sr)
    t = np.arange(n) / sr
    env = np.minimum(1, t / 0.015) * np.exp(-t * 45)
    return (_filt(_noise(n, 31), sr, "bandpass", (4000, 12000)) * env * 0.6).astype(np.float32)


def tambourine(sr, freqs, dur):
    n = int(0.2 * sr)
    t = np.arange(n) / sr
    jingle = sum(np.sin(2 * np.pi * f * t) for f in (5300, 7100, 8900)) / 3
    x = (_filt(_noise(n, 41), sr, "highpass", 6000) * 0.7 + jingle * 0.3) * np.exp(-t * 22)
    return x.astype(np.float32)


def crash(sr, freqs, dur):
    n = int(2.0 * sr)
    t = np.arange(n) / sr
    return (_filt(_noise(n, 51), sr, "highpass", 4000) * np.exp(-t * 2.2) * 0.5).astype(np.float32)


def bass_saw(sr, freqs, dur):
    f = freqs[0]
    n = int(dur * sr)
    x = _filt(_saw(f, n, sr), sr, "lowpass", min(f * 6, 1200))
    x = np.tanh(1.8 * (0.9 * x + 0.8 * np.sin(2 * np.pi * f * np.arange(n) / sr)))  # a solid fundamental under the buzz
    return (x * _env(n, sr, 0.004, 0.25, 0.75, 0.03)).astype(np.float32)


def sub(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = freqs[0]  # overtones let small speakers hint at the note
    x = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    return (x * _env(n, sr, 0.005, 0.3, 0.8, 0.03)).astype(np.float32)


def upright(sr, freqs, dur):
    """Plucked acoustic/upright bass for country, jazz, folk."""
    n = int(max(dur, 0.3) * sr)
    x = _karplus(freqs[0], n, sr, decay=0.992, brightness=0.15, seed=3)
    x = _filt(x, sr, "lowpass", 900)
    return (x * _env(n, sr, 0.002, 0.5, 0.4, 0.04) * 1.6).astype(np.float32)


def pluck(sr, freqs, dur):
    n = int(max(dur, 0.25) * sr)
    return sum(_karplus(f, n, sr, 0.995, 0.6, seed=i) for i, f in enumerate(freqs)).astype(np.float32) / max(1, len(freqs)) ** 0.5


def banjo(sr, freqs, dur):
    n = int(max(dur, 0.3) * sr)
    x = sum(_karplus(f * 2, n, sr, 0.985, 0.95, seed=7 + i) for i, f in enumerate(freqs))
    x = _filt(x, sr, "highpass", 300)
    return (x * 0.8).astype(np.float32)


def strum(sr, freqs, dur):
    """Acoustic guitar strum: chord tones spread across two octaves, slightly staggered."""
    n = int(max(dur, 0.35) * sr)
    voicing = sorted(list(freqs) + [freqs[0] * 2, freqs[-1] * 2])
    out = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(voicing):
        off = int(i * 0.012 * sr)
        if off < n:
            out[off:] += _karplus(f, n - off, sr, 0.994, 0.55, seed=60 + i)
    out = _filt(out, sr, "highpass", 90)
    return (out * _env(n, sr, 0.001, dur, 0.6, 0.05) / len(voicing) ** 0.5).astype(np.float32)


def supersaw(sr, freqs, dur):
    """Detuned saw chord stab (EDM/trance)."""
    n = int(dur * sr)
    out = np.zeros(n, dtype=np.float32)
    for f in freqs:
        for det in (-0.12, -0.05, 0.0, 0.05, 0.12):
            out += _saw(f * 2 ** (det / 12), n, sr, phase=np.random.default_rng(int(f)).uniform(0, 6))
    out = _filt(out, sr, "lowpass", 9000)
    return (out * _env(n, sr, 0.005, 0.2, 0.5, 0.05) / (5 * len(freqs)) ** 0.5).astype(np.float32)


def anthem(sr, freqs, dur):
    """Festival lead: seven wide saws, open at the top, with a snap of noise on the front of every note."""
    n = int(dur * sr)
    out = np.zeros(n, dtype=np.float32)
    for f in freqs:
        for det in (-0.2, -0.13, -0.06, 0.0, 0.06, 0.13, 0.2):
            out += _saw(f * 2 ** (det / 12), n, sr, phase=np.random.default_rng(int(f * 10 + det * 100) & 0xFFFF).uniform(0, 6))
    out = _filt(out, sr, "highpass", 280) / (7 * len(freqs)) ** 0.5
    out = out + 0.8 * _filt(out, sr, "highpass", 3500, order=1)
    t = np.arange(n) / sr
    snap_ = _filt(_noise(n, 77), sr, "highpass", 5000) * np.exp(-t * 60) * 0.35
    return ((out + snap_) * _env(n, sr, 0.003, 0.25, 0.6, 0.03)).astype(np.float32)


def uplifter(sr, freqs, dur):
    """A synth note climbing two octaves while its filter opens: tension you can hum."""
    n = int(dur * sr)
    if n < 64:
        return np.zeros(max(n, 1), dtype=np.float32)
    x = np.linspace(0, 1, n)
    ph = np.cumsum(freqs[0] * 2 ** (2 * x ** 1.6)) / sr
    out = sum(np.sin(2 * np.pi * k * ph + k) / k * np.clip(1.2 + 11 * x - k, 0, 1) for k in range(1, 13))
    return (out * (0.08 + 0.92 * x ** 1.5) * 0.5).astype(np.float32)


def softlead(sr, freqs, dur):
    """Tropical-house lead: a round, breathy pluck that opens quickly and closes softly."""
    n = int(max(dur, 0.2) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        glide = f * (1 - 0.03 * np.exp(-t * 60))  # a tiny scoop into the note
        ph = 2 * np.pi * np.cumsum(glide) / sr
        for det in (-0.07, 0.07):
            for k in range(1, min(14, int(9000 // f)) + 1):  # overtones fade faster the higher they are
                out += np.sin(k * ph * 2 ** (det / 12) + k * det * 9) / k * np.exp(-t * (0.8 * k)) * (0.5 if k > 1 else 0.9)
    breath = _filt(_noise(n, 23), sr, "bandpass", (1500, 6000)) * np.exp(-t * 25) * 0.15
    return ((out / (2 * len(freqs)) ** 0.5 + breath) * _env(n, sr, 0.008, 0.35, 0.45, 0.08) * 0.8).astype(np.float32)


def pad(sr, freqs, dur):
    n = int(dur * sr)
    out = sum(_saw(f * 2 ** (d / 12), n, sr) for f in freqs for d in (-0.08, 0.08))
    out = _filt(out, sr, "lowpass", 1800)
    return (out * _env(n, sr, min(0.4, dur / 3), 0.1, 1.0, min(0.5, dur / 3)) / (2 * len(freqs)) ** 0.5).astype(np.float32)


def piano(sr, freqs, dur):
    n = int(max(dur, 0.4) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        for k, amp in ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.12), (5, 0.06)):
            out += amp * np.sin(2 * np.pi * f * k * 1.0005 ** k * t) * np.exp(-t * (2.5 + k * 1.2))
    out *= _env(n, sr, 0.002, 1.0, 1.0, 0.06)
    return (out / len(freqs) ** 0.5 * 0.6).astype(np.float32)


def warmpiano(sr, freqs, dur):
    """Soft, close piano: slightly stretched partials, detuned string pairs, felt hammer, long singing decay."""
    n = int((max(dur, 0.3) + 0.12) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        slow = 0.7 * (f / 260) ** 0.5  # low strings ring longer
        for k in range(1, 9):
            fk = f * k * (1 + 0.0004 * k * k) ** 0.5
            if fk > 7000:
                break
            amp = k ** -1.35 * (0.6 if k == 7 else 1.0)
            decay = 0.65 * np.exp(-t * slow * (1.6 + 1.3 * k)) + 0.35 * np.exp(-t * slow * (0.5 + 0.45 * k))
            out += amp * decay * (np.sin(2 * np.pi * fk * 0.9997 * t + k) + np.sin(2 * np.pi * fk * 1.0003 * t + 2 * k)) * 0.5
    out += _filt(_noise(n, 41), sr, "lowpass", 900) * np.exp(-t * 60) * 0.25
    return (out / len(freqs) ** 0.5 * _env(n, sr, 0.004, 1.0, 1.0, 0.12) * 0.7).astype(np.float32)


def rhodes(sr, freqs, dur):
    n = int(max(dur, 0.4) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        mod = np.sin(2 * np.pi * f * t) * 1.2 * np.exp(-t * 6)
        out += np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 1.8)
    out *= 1 + 0.25 * np.sin(2 * np.pi * 4.5 * t)  # tremolo
    out *= _env(n, sr, 0.003, 1.0, 1.0, 0.08)
    return (out / len(freqs) ** 0.5 * 0.5).astype(np.float32)


def organ(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = sum(a * np.sin(2 * np.pi * f * m * t) for f in freqs for m, a in ((0.5, 0.6), (1, 1.0), (2, 0.5), (3, 0.25), (4, 0.15)))
    return (out * _env(n, sr, 0.005, 0.05, 0.9, 0.02) / (2.5 * len(freqs) ** 0.5)).astype(np.float32)


def power(sr, freqs, dur):
    """Distorted power chord (root, fifth, octave) for rock."""
    n = int(dur * sr)
    root = freqs[0]
    x = sum(_saw(f, n, sr) for f in (root, root * 1.4983, root * 2))
    x = np.tanh(4 * x)
    x = _filt(_filt(x, sr, "lowpass", 3500), sr, "highpass", 80)
    return (x * _env(n, sr, 0.003, 0.2, 0.8, 0.03) * 0.5).astype(np.float32)


def lead(sr, freqs, dur):
    """Square-ish synth lead, used for arpeggios."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    x = np.sign(np.sin(2 * np.pi * f * t)) * 0.6 + np.sin(2 * np.pi * f * 2.003 * t) * 0.3
    x = _filt(x, sr, "lowpass", 3000)
    return (x * _env(n, sr, 0.003, 0.12, 0.4, 0.03) * 0.5).astype(np.float32)


def hardkick(sr, freqs, dur):
    """Distorted hardstyle / gabber kick with a long pitched tail."""
    n = int(max(dur, 0.4) * sr)
    t = np.arange(n) / sr
    f = 50 + 200 * np.exp(-t * 18)
    x = np.tanh(6 * np.sin(2 * np.pi * np.cumsum(f) / sr)) * np.exp(-t * 4.5)
    return (_filt(x, sr, "lowpass", 2500) * 0.9).astype(np.float32)


def cowbell(sr, freqs, dur):
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    x = np.sign(np.sin(2 * np.pi * 587 * t)) + np.sign(np.sin(2 * np.pi * 845 * t))
    return (_filt(x, sr, "bandpass", (500, 3000)) * np.exp(-t * 14) * 0.35).astype(np.float32)


def conga(sr, freqs, dur):
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    f = 200 + 60 * np.exp(-t * 40)
    x = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 14)
    slap = _filt(_noise(n, 61), sr, "bandpass", (1000, 4000)) * np.exp(-t * 120) * 0.3
    return (x + slap).astype(np.float32)


def clave(sr, freqs, dur):
    n = int(0.12 * sr)
    t = np.arange(n) / sr
    return (np.sin(2 * np.pi * 2500 * t) * np.exp(-t * 60) * 0.6).astype(np.float32)


def snareroll(sr, freqs, dur):
    """Tight snare for build-up rolls."""
    n = int(0.12 * sr)
    t = np.arange(n) / sr
    return (_filt(_noise(n, 71), sr, "bandpass", (1200, 8000)) * np.exp(-t * 40)).astype(np.float32)


def riser(sr, freqs, dur):
    """White-noise sweep that builds tension up to a drop."""
    n = int(dur * sr)
    if n < 64:
        return np.zeros(max(n, 1), dtype=np.float32)
    x = _noise(n, 81)
    out = np.zeros(n, dtype=np.float32)
    blocks = 32
    for b in range(blocks):
        a, e = b * n // blocks, (b + 1) * n // blocks
        f = 400 * (12000 / 400) ** (b / (blocks - 1))
        out[a:e] = _filt(x[a:e], sr, "bandpass", (f * 0.6, f * 1.4))
    return (out * np.linspace(0.05, 1, n) ** 2 * 0.6).astype(np.float32)


def impact(sr, freqs, dur):
    """Boom + crash that lands on a drop."""
    n = int(2.5 * sr)
    t = np.arange(n) / sr
    boom = np.sin(2 * np.pi * np.cumsum(35 + 60 * np.exp(-t * 6)) / sr) * np.exp(-t * 1.8)
    noise = _filt(_noise(n, 91), sr, "highpass", 3000) * np.exp(-t * 2.5) * 0.4
    return (boom + noise).astype(np.float32)


def logdrum(sr, freqs, dur):
    """Amapiano log drum: a pitched, gliding, slightly distorted bass hit."""
    f0 = freqs[0] if freqs else 55.0
    while f0 > 90:
        f0 /= 2
    n = int(max(dur, 0.3) * sr)
    t = np.arange(n) / sr
    f = f0 * (1 + 0.5 * np.exp(-t * 25))
    x = np.tanh(2.5 * np.sin(2 * np.pi * np.cumsum(f) / sr)) * np.exp(-t * 3.5)
    return x.astype(np.float32)


def reversebass(sr, freqs, dur):
    """Hardstyle's other half: a driven saw that swells in between the kicks and stops dead at the next one."""
    n = int(dur * sr)
    f = freqs[0]
    x = np.tanh(2.5 * (_saw(f, n, sr) + 0.8 * np.sin(2 * np.pi * f * np.arange(n) / sr)))
    x = _filt(x, sr, "lowpass", 700)
    swell = np.clip(np.linspace(0, 1.25, n), 0, 1) ** 1.5
    k = min(n, int(0.008 * sr))
    swell[n - k :] *= np.linspace(1, 0, k)
    return (x * swell * 0.8).astype(np.float32)


def reese(sr, freqs, dur):
    """Drum & bass reese: two detuned saws beating against each other."""
    f = freqs[0]
    n = int(dur * sr)
    x = _saw(f * 1.012, n, sr) + _saw(f * 0.988, n, sr, phase=1.3)
    x = _filt(x, sr, "lowpass", 900)
    return (np.tanh(1.5 * x) * _env(n, sr, 0.01, 0.2, 0.9, 0.04) * 0.6).astype(np.float32)


def wobble(sr, freqs, dur):
    """Dubstep wobble bass: a saw through a low-pass filter opened and closed by an LFO."""
    f = freqs[0]
    n = int(dur * sr)
    x = np.tanh(2 * (_saw(f, n, sr) + 0.5 * _saw(f * 2.003, n, sr)))
    block = 256
    out = np.zeros(n, dtype=np.float32)
    cycles = 2.0  # wobbles per note
    for b in range(0, n, block):
        lfo = 0.5 - 0.5 * np.cos(2 * np.pi * cycles * b / max(n, 1))
        cutoff = 150 + 2400 * lfo
        out[b : b + block] = _filt(x[b : b + block], sr, "lowpass", cutoff, order=2)
    return (out * _env(n, sr, 0.005, 0.1, 1.0, 0.03) * 0.8).astype(np.float32)


def chip(sr, freqs, dur):
    """8-bit square wave (chiptune)."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in freqs) / len(freqs)
    out = np.round(out * 8) / 8  # 4-bit-ish steps
    return (out * _env(n, sr, 0.001, 0.08, 0.7, 0.01) * 0.3).astype(np.float32)


def strings(sr, freqs, dur):
    """String section: many slightly detuned saws with vibrato and a slow bow attack."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    rng = np.random.default_rng(13)
    for f in freqs:
        for _ in range(4):
            vib = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.5, 6) * t + rng.uniform(0, 6))
            ph = 2 * np.pi * np.cumsum(f * rng.uniform(0.997, 1.003) * vib) / sr
            out += sum(np.sin(k * ph) / k for k in range(1, 9))
    out = _filt(out.astype(np.float32), sr, "lowpass", 4500)
    return (out * _env(n, sr, min(0.25, dur / 3), 0.1, 1.0, min(0.3, dur / 3)) / (4 * len(freqs)) ** 0.5 * 0.5).astype(np.float32)


def brass(sr, freqs, dur):
    """Brass stab: saws through a filter that opens on the attack."""
    n = int(dur * sr)
    out = np.zeros(n, dtype=np.float32)
    for f in freqs:
        out += _saw(f, n, sr) + _saw(f * 1.004, n, sr, phase=0.7)
    env = _env(n, sr, 0.03, 0.15, 0.75, 0.05)
    bright = _filt(out, sr, "lowpass", 3500)
    dark = _filt(out, sr, "lowpass", 900)
    att = np.exp(-np.arange(n) / sr * 6)
    return ((dark + (bright - dark) * att) * env / (2 * len(freqs)) ** 0.5 * 0.6).astype(np.float32)


def fiddle(sr, freqs, dur):
    """Solo fiddle line with vibrato that develops over the note."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
    ph = 2 * np.pi * np.cumsum(f * vib) / sr
    x = sum(np.sin(k * ph) / k ** 0.9 for k in range(1, 12))
    x = _filt(_filt(x.astype(np.float32), sr, "bandpass", (250, 6000)), sr, "highpass", 200)
    return (x * _env(n, sr, 0.05, 0.1, 0.9, 0.04) * 0.25).astype(np.float32)


def accordion(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        for det in (0.997, 1.003):  # musette tuning
            ph = 2 * np.pi * f * det * t
            out += np.sign(np.sin(ph)) * 0.4 + np.sin(2 * ph) * 0.3
    out = _filt(out.astype(np.float32), sr, "lowpass", 3000)
    return (out * _env(n, sr, 0.04, 0.05, 0.95, 0.05) / (2 * len(freqs)) ** 0.5 * 0.4).astype(np.float32)


def _bell_partials(sr, freqs, dur, partials, decay):
    n = int(max(dur, 0.6) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        for ratio, amp, d in partials:
            out += amp * np.sin(2 * np.pi * f * ratio * t) * np.exp(-t * d * decay)
    return (out * _env(n, sr, 0.001, 1.0, 1.0, 0.05) / len(freqs) ** 0.5).astype(np.float32)


def marimba(sr, freqs, dur):
    return _bell_partials(sr, freqs, dur, [(1, 1.0, 6), (4, 0.35, 14), (9.9, 0.08, 30)], 1.0) * 0.6


def vibes(sr, freqs, dur):
    x = _bell_partials(sr, freqs, dur, [(1, 1.0, 1.2), (4, 0.25, 3), (10, 0.05, 6)], 1.0)
    t = np.arange(len(x)) / sr
    return (x * (1 + 0.3 * np.sin(2 * np.pi * 5 * t)) * 0.45).astype(np.float32)


def steelpan(sr, freqs, dur):
    return _bell_partials(sr, freqs, dur, [(1, 1.0, 3), (2, 0.6, 4), (3, 0.25, 6), (4.02, 0.12, 8)], 1.0) * 0.45


def bell(sr, freqs, dur):
    return _bell_partials(sr, freqs, dur, [(1, 1.0, 1.0), (2.76, 0.5, 1.6), (5.4, 0.25, 2.5), (8.93, 0.12, 4)], 1.0) * 0.4


def flute(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5 * t)
    ph = 2 * np.pi * np.cumsum(f * vib) / sr
    tone = np.sin(ph) + 0.15 * np.sin(2 * ph)
    breath = _filt(_noise(n, 17), sr, "bandpass", (f, min(f * 4, 9000))) * 0.12
    return ((tone + breath) * _env(n, sr, 0.06, 0.1, 0.9, 0.06) * 0.4).astype(np.float32)


def glide_line(events: list[tuple], sr: int, n: int, kind: str = "panflute", glide: float = 0.022) -> np.ndarray:
    """One player's melody as a single unbroken voice whose pitch slides from note to note.

    events: (start second, seconds long, midi note, midi note to fall to at the end or None).
    kind: "panflute" (hollow and breathy) or "pluck" (square wave behind a filter that snaps shut).
    """
    events = sorted(e for e in events if 0 <= e[0] * sr < n - 1)
    if not events:
        return np.zeros((2, n), dtype=np.float32)
    first, end = int(events[0][0] * sr), min(n, int((events[-1][0] + events[-1][1] + 0.4) * sr))
    m = end - first
    goal, amp, since = np.zeros(m), np.zeros(m), np.zeros(m)
    attack, release = (0.028, 0.07) if kind == "panflute" else (0.005, 0.06)
    for j, (t0, length, note, fall) in enumerate(events):
        i = int(t0 * sr) - first
        k = int(events[j + 1][0] * sr) - first if j + 1 < len(events) else m
        x = np.arange(k - i) / sr
        goal[i:k], since[i:k] = note, x
        if fall is not None:
            part = np.clip((x - 0.35 * length) / (0.6 * length), 0, 1)
            goal[i:k] += (fall - note) * part
        body = np.exp(-x * 0.9) if kind == "panflute" else 0.35 + 0.65 * np.exp(-x / 0.16)
        amp[i:k] = np.clip(x / attack, 0, 1) * body * np.clip((length + release - x) / release, 0, 1)
    a = np.exp(-1 / (glide * sr))
    pitch = signal.lfilter([1 - a], [1, -a], goal - goal[0]) + goal[0]
    amp = signal.lfilter([1 - np.exp(-1 / (0.002 * sr))], [1, -np.exp(-1 / (0.002 * sr))], amp)  # no clicks
    pitch += 0.18 * np.clip((since - 0.18) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.2 * np.arange(m) / sr)
    freq = 440.0 * 2 ** ((pitch - 69) / 12)
    out = np.zeros((2, n), dtype=np.float32)
    for ear, cents in enumerate((-4, 4)):
        ph = 2 * np.pi * np.cumsum(freq * 2 ** (cents / 1200)) / sr + ear
        if kind == "panflute":  # a pipe closed at one end: mostly odd overtones, plus air
            y = np.sin(ph) + 0.10 * np.sin(2 * ph) + 0.22 * np.sin(3 * ph) + 0.05 * np.sin(5 * ph)
            air = _filt(_noise(m, 51 + ear), sr, "bandpass", (1800, 7000))
            y = y + air * (0.10 + 0.55 * np.exp(-since / 0.035))
        else:
            cut = 1.2 + 7.0 * np.exp(-since / 0.09)  # filter opening, in overtones
            y = np.zeros(m)
            for k in (1, 2, 3, 5, 7, 9, 11, 13):
                y += np.sin(k * ph) / k * (0.35 if k == 2 else 1.0) / (1 + (k / cut) ** 4) ** 0.5 * (k * freq < 12000)
        out[ear, first:end] = y * amp * 0.5
    return out


def panflute(sr, freqs, dur):
    n = int((dur + 0.45) * sr)
    return sum(glide_line([(0.0, dur, 69 + 12 * np.log2(f / 440), None)], sr, n) for f in freqs).mean(axis=0).astype(np.float32)


def choir(sr, freqs, dur):
    """'Aah' choir pad: buzzy voices filtered through vowel formants."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    src = np.zeros(n)
    rng = np.random.default_rng(23)
    for f in freqs:
        for _ in range(3):
            vib = 1 + 0.005 * np.sin(2 * np.pi * rng.uniform(4.5, 6) * t + rng.uniform(0, 6))
            ph = 2 * np.pi * np.cumsum(f * rng.uniform(0.996, 1.004) * vib) / sr
            src += sum(np.sin(k * ph) / k for k in range(1, 20))
    src = src.astype(np.float32)
    out = sum(_filt(src, sr, "bandpass", (fc * 0.85, fc * 1.15)) * g for fc, g in ((730, 1.0), (1090, 0.5), (2440, 0.25)))
    return (out * _env(n, sr, min(0.3, dur / 3), 0.1, 1.0, min(0.3, dur / 3)) / (3 * len(freqs)) ** 0.5 * 0.9).astype(np.float32)


def guitar(sr, freqs, dur):
    """Clean electric guitar chord (slightly overdriven pluck)."""
    n = int(max(dur, 0.25) * sr)
    out = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        off = int(i * 0.006 * sr)
        out[off:] += _karplus(f, n - off, sr, 0.996, 0.7, seed=110 + i)
    out = np.tanh(1.8 * out) * _env(n, sr, 0.001, dur, 0.7, 0.03)
    return (_filt(out, sr, "lowpass", 5000) / len(freqs) ** 0.5).astype(np.float32)


def sitar(sr, freqs, dur):
    n = int(max(dur, 0.4) * sr)
    x = _karplus(freqs[0], n, sr, 0.997, 0.9, seed=33)
    buzz = np.tanh(6 * x) * 0.3  # the bridge 'jawari' buzz
    t = np.arange(n) / sr
    sympathetic = 0.15 * np.sin(2 * np.pi * freqs[0] * 2 * t) * np.exp(-t * 2)
    return ((x + buzz + sympathetic) * 0.6).astype(np.float32)


VOICES = {
    "kick": kick, "clubkick": clubkick, "kick808": kick808, "hardkick": hardkick, "snare": snare, "clap": clap, "rim": rim, "snap": snap,
    "hat": hat, "openhat": openhat, "ride": ride, "shaker": shaker, "tambourine": tambourine, "crash": crash,
    "cowbell": cowbell, "conga": conga, "clave": clave, "snareroll": snareroll, "riser": riser, "uplifter": uplifter, "impact": impact,
    "bass": bass_saw, "sub": sub, "upright": upright, "reese": reese, "reversebass": reversebass, "wobble": wobble, "logdrum": logdrum,
    "pluck": pluck, "banjo": banjo, "strum": strum, "guitar": guitar, "power": power, "sitar": sitar,
    "supersaw": supersaw, "anthem": anthem, "softlead": softlead, "pad": pad, "strings": strings, "choir": choir, "brass": brass,
    "piano": piano, "warmpiano": warmpiano, "rhodes": rhodes, "organ": organ, "accordion": accordion,
    "lead": lead, "chip": chip, "fiddle": fiddle, "flute": flute, "panflute": panflute,
    "marimba": marimba, "vibes": vibes, "steelpan": steelpan, "bell": bell,
}
DRUMS = {"kick", "clubkick", "ride", "hardkick", "snare", "clap", "snap", "rim", "hat", "openhat", "shaker", "tambourine", "crash",
         "cowbell", "conga", "clave", "snareroll", "riser", "impact"}
BASS = {"bass", "sub", "upright", "reese", "reversebass", "wobble", "logdrum", "kick808"}

# How instruments are grouped in menus
CATEGORIES = {
    "Drums & percussion": ["kick", "clubkick", "kick808", "hardkick", "snare", "clap", "snap", "rim", "hat", "openhat", "ride", "shaker",
                           "tambourine", "crash", "cowbell", "conga", "clave"],
    "Bass": ["bass", "sub", "upright", "reese", "reversebass", "wobble", "logdrum"],
    "Guitars & strings": ["strum", "guitar", "power", "pluck", "banjo", "sitar", "fiddle", "strings"],
    "Keys": ["piano", "warmpiano", "rhodes", "organ", "accordion"],
    "Synths": ["supersaw", "anthem", "softlead", "pad", "lead", "chip"],
    "Voices & winds": ["choir", "brass", "flute", "panflute"],
    "Mallets & bells": ["marimba", "vibes", "steelpan", "bell"],
    "FX": ["riser", "uplifter", "impact", "snareroll"],
}


# What a newly added instrument plays until you edit it: (pattern, notes, octave, note length in 16ths)
DEFAULT_PARTS = {
    "clubkick": ("X...X...X...X...", "R", 2, 1), "ride": ("x.x.x.x.x.x.x.x.", "R", 2, 1),
    "anthem": ("X..X..X..X..X.X.", "A", 4, 2), "uplifter": ("x" + "." * 63, "R", 3, 64),
    "kick": ("X...X...X...X...", "R", 2, 1), "kick808": ("X.........X.....", "R", 1, 6), "hardkick": ("X...X...X...X...", "R", 2, 1),
    "snare": ("....X.......X...", "R", 2, 1), "clap": ("....X.......X...", "R", 2, 1), "rim": ("....x.......x...", "R", 2, 1),
    "snap": ("....X.......X...", "R", 2, 1), "warmpiano": ("x.......x.......", "C", 3, 8), "panflute": ("x...x...x...x...", "A", 4, 3),
    "hat": ("x.x.x.x.x.x.x.x.", "R", 2, 1), "openhat": ("..x...x...x...x.", "R", 2, 1), "shaker": ("xxxxxxxxxxxxxxxx", "R", 2, 1),
    "tambourine": ("x.x.x.x.x.x.x.x.", "R", 2, 1), "crash": ("X" + "." * 63, "R", 2, 1), "cowbell": ("x..x..x...x..x..", "R", 2, 1),
    "conga": ("..x.x..x..x.x..x", "R", 2, 1), "clave": ("x..x..x...x.x...", "R", 2, 1), "snareroll": ("." * 12 + "xxxx", "R", 2, 1),
    "riser": ("x" + "." * 63, "R", 2, 64), "impact": ("X" + "." * 63, "R", 2, 1),
    "bass": ("x.x.x.x.x.x.x.x.", "R", 1, 1), "sub": ("x.......x.......", "R", 1, 7), "upright": ("x.......x.......", "R5", 1, 6),
    "reversebass": ("..x...x...x...x.", "R", 1, 2), "reese": ("x...............", "R", 1, 15), "wobble": ("x.......x.......", "R", 1, 8), "logdrum": ("x..x..x.....x...", "R", 1, 2),
    "pluck": ("x..x..x...x..x..", "A", 3, 1), "banjo": ("x.xx.xx.x.xx.xx.", "A", 3, 2), "strum": ("x...x.x.x...x.x.", "C", 3, 3),
    "guitar": ("x.x.x.x.x.x.x.x.", "A", 3, 2), "power": ("x.x.x.x.x.x.x.x.", "R", 2, 1), "sitar": ("x..x..x.x.......", "A", 3, 3),
    "fiddle": ("x...x...x...x...", "A", 4, 4), "strings": ("x...............", "C", 3, 16),
    "supersaw": ("x.....x.....x...", "C", 4, 1.5), "pad": ("x...............", "C", 3, 16), "softlead": ("x..x..x...x.x...", "A", 4, 2.2), "lead": ("xxxxxxxxxxxxxxxx", "A", 4, 1),
    "chip": ("x.x.x.x.x.x.x.x.", "A", 4, 1), "piano": ("x.......x.......", "C", 3, 8), "rhodes": ("x.......x.......", "C", 3, 8),
    "organ": ("..x...x...x...x.", "C", 4, 1.2), "accordion": ("x.x.x.x.x.x.x.x.", "C", 3, 1.5),
    "choir": ("x...............", "C", 3, 16), "brass": ("x.....x.....x...", "C", 3, 2), "flute": ("x...x...x...x...", "A", 4, 3),
    "marimba": ("x.xx.x.xx.x.x.x.", "A", 3, 1), "vibes": ("x...x...x...x...", "A", 4, 3), "steelpan": ("x..x..x...x..x..", "A", 4, 1),
    "bell": ("x.......x.......", "A", 5, 4),
}


def default_layer(sound: str, **overrides) -> "Layer":
    """A sensible part for `sound`, ready to layer on any song."""
    if sound not in VOICES:
        raise ValueError(f"unknown instrument '{sound}'. Choose from: {', '.join(sorted(VOICES))}")
    pattern, notes, octave, length = DEFAULT_PARTS.get(sound, ("x...x...x...x...", "R", 3, 1))
    kw = dict(pattern=pattern, notes=notes, octave=octave, length=length, gain_db=-6.0 if sound in DRUMS else -12.0,
              follow_energy=False, name=f"added {sound}")
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return Layer(sound, **kw)


def role(sound: str) -> str:
    """drums | bass | music (used for genre fusion). The 808 travels with the drums."""
    if sound in DRUMS or sound == "kick808":
        return "drums"
    if sound in BASS:
        return "bass"
    return "music"


@lru_cache(maxsize=4096)
def _render_voice(sound: str, sr: int, freqs: tuple[float, ...], dur_ms: int) -> np.ndarray:
    return VOICES[sound](sr, freqs, dur_ms / 1000.0)


# ---------------------------------------------------------------- sequencer


@dataclass
class Layer:
    """One instrument part.

    pattern: one character per 16th note, 16 per bar (32 = a 2-bar loop, etc.).
             'X' accent, 'x' normal, '-' ghost note, '.' rest.
    notes:   for tonal voices, cycles across the hits in a bar:
             R root, 3 third, 5 fifth, 7 seventh, 8 octave, C whole chord, J the same with its seventh (where the style
             asked for one), A arpeggio (next chord tone).
    """

    sound: str
    pattern: str
    notes: str = "R"
    octave: int = 2
    gain_db: float = 0.0
    pan: float = 0.0
    length: float = 1.0  # note length in 16th steps (tonal voices)
    follow_energy: bool = True  # sit out quiet bars (intros, breakdowns)
    name: str = ""
    bars: list[int] | None = None  # play only in these bars (None = every bar)

    def __post_init__(self):
        if self.sound not in VOICES:
            raise ValueError(f"unknown instrument '{self.sound}'. Choose from: {', '.join(sorted(VOICES))}")
        if len(self.pattern) % 16:
            raise ValueError(f"pattern for {self.sound} must be a multiple of 16 steps, got {len(self.pattern)}")
        self.name = self.name or self.sound


_VEL = {"X": 1.0, "x": 0.75, "-": 0.4}


def _chord_freqs(chord: Chord, octave: int, symbol: str, arp_index: int) -> tuple[float, ...]:
    base = 12 * (octave + 1) + chord.root
    third = 4 if chord.quality == "maj" else 3
    seventh = 11 if chord.quality == "maj" else 10
    tones = {"R": 0, "3": third, "5": 7, "7": seventh, "8": 12}
    if symbol in "CJ":
        # voice-lead: keep the chord inside one octave so changes move by small steps, not leaps
        low = 12 * (octave + 2) - 5
        return tuple(midi_to_hz(low + (chord.root + o - low) % 12) for o in (0, third, 7) + ((chord.seventh,) if symbol == "J" and chord.seventh else ()))
    if symbol == "A":
        arp = [0, third, 7, 12, 7, third]
        return (midi_to_hz(base + 12 + arp[arp_index % len(arp)]),)
    return (midi_to_hz(base + tones.get(symbol, 0)),)


def step_grid(bar: np.ndarray, swing: float = 0.0, shuffle: float = 0.0) -> np.ndarray:
    """16 step start-times for one bar given its 5 beat times.

    swing delays every off-beat 16th; shuffle delays every off-beat 8th (both 0..0.5 of a step pair).
    """
    steps = []
    for i in range(4):
        b0, b1 = bar[i], bar[i + 1]
        q = (b1 - b0) / 4
        s = [b0, b0 + q, b0 + 2 * q, b0 + 3 * q]
        s[1] += swing * q
        s[3] += swing * q
        s[2] += shuffle * 2 * q * 0.5
        steps.extend(s)
    return np.array(steps)


def bar_energy(y: np.ndarray, sr: int, analysis: Analysis) -> np.ndarray:
    """RMS of each bar relative to the song's median bar (1.0 = typical)."""
    mono = y.mean(axis=0) if y.ndim == 2 else y
    vals = []
    for bar in analysis.bars():
        a, b = int(bar[0] * sr), int(bar[-1] * sr)
        seg = mono[a:b]
        vals.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    vals = np.array(vals)
    med = np.median(vals) if len(vals) else 1.0
    return vals / (med + 1e-9)


LOWEST_BASS = 41.0  # Hz (low E). Lower roots vanish on most speakers, so they play an octave up
WIDE = {"supersaw", "anthem", "softlead", "pad", "strings", "choir", "pluck", "lead", "organ", "brass", "rhodes", "piano", "warmpiano",
        "strum", "guitar", "power"}  # rhythm guitars are recorded twice, one for each ear
AIRY = {"hat": 0.7, "openhat": 0.8, "ride": 0.8, "crash": 0.9, "shaker": 0.8, "tambourine": 0.8, "clap": 0.5}  # cymbals fill the room; in one spot they leave the top of a mix mono


@lru_cache(maxsize=64)
def _around(sound: str, sr: int, ms: int, amount: float) -> np.ndarray:
    """Spread a hiss to both ears. What the ears hear differently cancels out in mono, so nothing is lost there."""
    x = _render_voice(sound, sr, (), ms)
    side = np.concatenate([x, np.zeros(int(0.02 * sr), dtype=x.dtype)])
    for late in (1.7, 3.1, 4.7):  # all-passes: the same tone, its waves shuffled in time
        d = int(late * sr / 1000)
        b, a = np.zeros(d + 1), np.zeros(d + 1)
        b[0], b[d], a[0], a[d] = -0.6, 1.0, 1.0, -0.6
        side = signal.lfilter(b, a, side)
    side = side[: len(x)] * np.minimum(1.0, np.arange(len(x), 0, -1) / (0.005 * sr)) * amount
    return np.stack([x + side, x - side]).astype(np.float32)


def render_note(sound: str, sr: int, freqs: tuple[float, ...], dur: float) -> np.ndarray:
    """One note in stereo. Wide sounds are played twice, a few cents apart, one for each ear."""
    ms = max(10, int(round(dur * 100)) * 10)
    if sound in AIRY:
        return _around(sound, sr, ms, AIRY[sound]) * 0.7071
    if sound not in WIDE:
        x = _render_voice(sound, sr, tuple(round(f, 2) for f in freqs), ms)
        return np.stack([x, x]) * 0.7071
    cents = 3 if sound in ("piano", "warmpiano", "rhodes", "pluck", "strum", "guitar") else 6
    left, right = (_render_voice(sound, sr, tuple(round(f * 2 ** (c / 1200), 2) for f in freqs), ms) for c in (-cents, cents))
    k = min(len(left), len(right))
    out = np.stack([left[:k], right[:k]]) * 0.7071
    if sound in ("strum", "guitar", "power"):  # two plucked strings share very little; keep a solid middle
        out = out.mean(axis=0) + 0.6 * (out - out.mean(axis=0))
    return out


def render_layers(layers: list[Layer], analysis: Analysis, sr: int, n_samples: int, swing: float = 0.0,
                  shuffle: float = 0.0, humanize: float = 0.0, energy: np.ndarray | None = None,
                  energy_threshold: float = 0.45) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Render every layer on the beat grid. Returns (stereo mix, {layer name: hit times})."""
    mix = np.zeros((2, n_samples), dtype=np.float32)
    hits: dict[str, list[float]] = {}
    rng = np.random.default_rng(42)
    bars = analysis.bars()
    chords = analysis.chords or [Chord(analysis.key_root, "maj" if analysis.mode == "major" else "min")]
    for layer in layers:
        part = np.zeros((2, n_samples), dtype=np.float32)
        times: list[float] = []
        loop_bars = len(layer.pattern) // 16
        only = set(layer.bars) if layer.bars is not None else None
        for bi, bar in enumerate(bars):
            if only is not None and bi not in only:
                continue
            if layer.follow_energy and energy is not None and bi < len(energy) and energy[bi] < energy_threshold:
                continue
            chord = chords[min(bi, len(chords) - 1)]
            grid = step_grid(bar, swing, shuffle)
            step_dur = (bar[-1] - bar[0]) / 16
            pat = layer.pattern[(bi % loop_bars) * 16 : (bi % loop_bars + 1) * 16]
            hit_no = 0
            for si, ch in enumerate(pat):
                if ch not in _VEL:
                    continue
                t = grid[si] + (rng.normal(0, humanize * 0.004) if humanize else 0.0)
                start = int(max(0.0, t) * sr)
                if start >= n_samples:
                    break
                if layer.sound in DRUMS:
                    freqs: tuple[float, ...] = ()
                    dur = step_dur * 4
                else:
                    sym = layer.notes[hit_no % len(layer.notes)]
                    freqs = _chord_freqs(chord, layer.octave, sym, hit_no)
                    if layer.sound in BASS and freqs[0] < LOWEST_BASS:
                        freqs = tuple(f * 2 for f in freqs)
                    dur = step_dur * layer.length
                hit_no += 1
                vel = _VEL[ch] * (1 + rng.normal(0, 0.05 * humanize) if humanize else 1.0)
                note = render_note(layer.sound, sr, freqs, dur)
                end = min(n_samples, start + note.shape[1])
                part[:, start:end] += vel * note[:, : end - start]
                times.append(t)
        angle = (layer.pan + 1) * np.pi / 4  # equal power: centre leaves the sound as it is
        mix += part * (np.array([[np.cos(angle)], [np.sin(angle)]], dtype=np.float32) * 2 ** 0.5 * 10 ** (layer.gain_db / 20))
        hits[layer.name] = np.array(times)
    return mix, {k: np.array(v) for k, v in hits.items()}
