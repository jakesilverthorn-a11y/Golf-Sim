"""Instruments and a step sequencer that locks them to a song's beat grid.

Synths and drum machines are generated from scratch; acoustic instruments play recorded notes (sampler.py).
Every sound is tuned to the song's own chords.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

from .sampler import LOUD, hit, play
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
    f = 49 + 32 * np.exp(-t * 13) + 110 * np.exp(-t * 110) + 900 * np.exp(-t * 340)  # half its weight above 60 Hz: punch
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 7.0) * np.clip((0.33 - t) / 0.08, 0, 1)
    click = _filt(_noise(n, 12), sr, "bandpass", (2500, 9000)) * np.exp(-t * 190) * 0.45
    return (np.tanh(1.4 * body) * 1.05 + 1.2 * click).astype(np.float32)


def partykick(sr, freqs, dur):
    """The kick of a big drop: a crack you hear on a phone, a punch in the chest, then a driven tail that carries the floor."""
    n = int(0.40 * sr)
    t = np.arange(n) / sr
    f = 50 + 35 * np.exp(-t * 24) + 160 * np.exp(-t * 120) + 1500 * np.exp(-t * 400)
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 4.8) * np.clip((0.39 - t) / 0.12, 0, 1)
    crack = _filt(_noise(n, 51), sr, "bandpass", (1800, 9000)) * np.exp(-t * 130) * 0.95
    knock = np.sin(2 * np.pi * np.cumsum(420 + 900 * np.exp(-t * 180)) / sr) * np.exp(-t * 75) * 0.3
    # between 150 Hz and 1 kHz a professional kick is 7 to 12 dB under its own bottom (seven sources); this one was 4 under, on top of the chords
    return (np.tanh(1.3 * body) * 1.05 + crack + knock).astype(np.float32)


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


def bigclap(sr, freqs, dur):
    """The clap of a club record: hands, a snare's body and a bright room, all on one hit you feel in the chest."""
    n = int(0.32 * sr)
    t = np.arange(n) / sr
    env = np.zeros(n)
    for off, g in ((0.0, 0.8), (0.009, 0.7), (0.019, 1.0)):
        i = int(off * sr)
        env[i:] += np.exp(-t[: n - i] * 110) * g
    hands = _filt(_noise(n, 41), sr, "bandpass", (1100, 7000)) * env * 1.1
    room = _filt(_noise(n, 42), sr, "bandpass", (1800, 11000)) * np.exp(-t * 17) * np.minimum(1, t / 0.012) * 0.42
    body = np.sin(2 * np.pi * np.cumsum(195 + 60 * np.exp(-t * 60)) / sr) * np.exp(-t * 32) * 0.55
    return (np.tanh(1.6 * (hands + room + body)) * _env(n, sr, 0.001, 1.0, 1.0, 0.03)).astype(np.float32)


def donk(sr, freqs, dur):
    """The bouncing bass of slap house: a knock on the front, a hollow note that closes at once, a round floor under it."""
    n = int(max(dur, 0.14) * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    knock = 1 + 0.5 * np.exp(-t * 90)
    ph = 2 * np.pi * np.cumsum(f * knock) / sr
    wood = np.sin(2 * ph + (4.5 * np.exp(-t * 26) + 0.5) * np.sin(2 * ph)) * np.exp(-t * 9)
    buzz = _swept(f, n, sr, _low(lambda u: 180 + 2600 * np.exp(-u * 30), 1.2), knock, (-0.06, 0.06), odd=0.35)
    x = np.tanh(1.7 * (0.9 * np.sin(ph) + 0.6 * wood + 0.7 * buzz))
    return (x * _env(n, sr, 0.002, 0.3, 0.45, 0.03)).astype(np.float32)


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


def pluck(sr, freqs, dur):
    n = int(max(dur, 0.25) * sr)
    return sum(_karplus(f, n, sr, 0.995, 0.6, seed=i) for i, f in enumerate(freqs)).astype(np.float32) / max(1, len(freqs)) ** 0.5


def supersaw(sr, freqs, dur):
    """Detuned saw chord stab (EDM/trance)."""
    n = int(dur * sr)
    out = np.zeros(n, dtype=np.float32)
    for f in freqs:
        for i, det in enumerate((-0.2, -0.13, -0.06, 0.0, 0.06, 0.13, 0.2)):
            out += _saw(f * 2 ** (det / 12), n, sr, phase=np.random.default_rng(int(f * 10) + i).uniform(0, 6))
    out = _filt(out, sr, "lowpass", 11000)
    return (out * _env(n, sr, 0.008, 0.25, 0.6, 0.05) / (7 * len(freqs)) ** 0.5).astype(np.float32)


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


def organ(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = sum(a * np.sin(2 * np.pi * f * m * t) for f in freqs for m, a in ((0.5, 0.6), (1, 1.0), (2, 0.5), (3, 0.25), (4, 0.15)))
    return (out * _env(n, sr, 0.005, 0.05, 0.9, 0.02) / (2.5 * len(freqs) ** 0.5)).astype(np.float32)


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


def _bell_partials(sr, freqs, dur, partials, decay):
    n = int(max(dur, 0.6) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        for ratio, amp, d in partials:
            out += amp * np.sin(2 * np.pi * f * ratio * t) * np.exp(-t * d * decay)
    return (out * _env(n, sr, 0.001, 1.0, 1.0, 0.05) / len(freqs) ** 0.5).astype(np.float32)


def bell(sr, freqs, dur):
    return _bell_partials(sr, freqs, dur, [(1, 1.0, 1.0), (2.76, 0.5, 1.6), (5.4, 0.25, 2.5), (8.93, 0.12, 4)], 1.0) * 0.4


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


def _swept(f: float, n: int, sr: int, shape, pitch=1.0, detune=(0.0,), odd: float = 1.0, top: float = 11000.0) -> np.ndarray:
    """A saw built from its overtones, each following `shape(hz) -> gain over time`: a synth filter that can move
    as fast as it likes without clicking. pitch: a curve to bend the note by; odd < 1 hollows it out like a square."""
    out = np.zeros(n)
    step = max(1, sr // 1000)
    slow, fine = np.arange(0, n + step, step), np.arange(n)
    for d in detune:
        ph = 2 * np.pi * np.cumsum(np.broadcast_to(np.asarray(f * 2 ** (d / 12) * pitch, dtype=float), (n,))) / sr + 7.1 * d
        for k in range(1, max(2, min(64, int(top / f))) + 1):
            g = np.broadcast_to(np.asarray(shape(k * f, slow / sr), dtype=float), slow.shape)
            if g.max() > 1e-3:
                out += np.sin(k * ph) / k * np.interp(fine, slow, g) * (odd if k % 2 == 0 else 1.0)
    return out / len(detune) ** 0.5


def _low(cut, reso: float = 0.0):
    """Shape of a synth low-pass whose cutoff moves: cut(t) in Hz; reso lifts what lies at the cutoff."""
    def shape(hz, t):
        x = hz / cut(t)
        return (1 + reso * np.exp(-((np.log2(x) / 0.22) ** 2))) / (1 + x**4) ** 0.75
    return shape


def _vowel(peaks):
    """Shape of a mouth: peaks(t) gives (Hz, gain, width in octaves) for each formant."""
    return lambda hz, t: 0.05 + sum(g * np.exp(-((np.log2(hz / c) / w) ** 2)) for c, g, w in peaks(t))


def hoover(sr, freqs, dur):
    """The old rave hoover: a swarm of saws sliding up into the note, with a growl an octave below."""
    n = int(max(dur, 0.12) * sr)
    t = np.arange(n) / sr
    bend = 2 ** (-5 * np.exp(-t * 28) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 6.5 * t))
    f = freqs[0]
    x = _swept(f, n, sr, _low(lambda u: 5200 + 0 * u, 0.2), bend, (-0.3, -0.12, 0.12, 0.3)) + 0.7 * _swept(f / 2, n, sr, _low(lambda u: 2600 + 0 * u), bend, (0.0,), odd=0.3)
    return (np.tanh(1.3 * x) * _env(n, sr, 0.008, 0.3, 0.8, 0.04) * 0.6).astype(np.float32)


def acid(sr, freqs, dur):
    """The 303: one saw through a filter that squeals shut."""
    n = int(max(dur, 0.1) * sr)
    x = _swept(freqs[0], n, sr, _low(lambda u: 380 + 3400 * np.exp(-u * 13), 5.0))
    return (np.tanh(1.1 * x) * _env(n, sr, 0.003, 0.18, 0.5, 0.02) * 0.6).astype(np.float32)


def stab(sr, freqs, dur):
    """House and rave chord stab: bright for an instant, then gone, like a sampled record."""
    n = int(max(dur, 0.22) * sr)
    out = sum(_swept(f, n, sr, _low(lambda u: 500 + 5500 * np.exp(-u * 16), 0.8), 1.0, (-0.08, 0.08)) for f in freqs)
    return (np.tanh(out / len(freqs) ** 0.5) * _env(n, sr, 0.002, 0.16, 0.12, 0.05) * 0.8).astype(np.float32)


def growl(sr, freqs, dur):
    """Talking bass: a driven saw whose two formants open and close, yah-yah."""
    n = int(max(dur, 0.12) * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    mouth = lambda u: 0.5 - 0.5 * np.cos(2 * np.pi * np.minimum(u / max(dur, 0.12), 1.0) * (2 if dur > 0.3 else 1))  # noqa: E731
    x = _swept(f, n, sr, _vowel(lambda u: ((300 + 600 * mouth(u), 1.0, 0.45), (900 + 1500 * mouth(u), 1.6, 0.35), (3000 + 0 * u, 0.7, 0.4))), 1.0, (-0.04, 0.04))
    x = np.tanh(3.5 * (x + 0.5 * np.sin(2 * np.pi * f * t)))
    return (x * _env(n, sr, 0.004, 0.2, 0.9, 0.03) * 0.5).astype(np.float32)


def talk(sr, freqs, dur):
    """Talk-box lead: a synth note said through a mouth, "wow". No singer's voice in it."""
    n = int(max(dur, 0.15) * sr)
    t = np.arange(n) / sr
    bend = 2 ** (-0.6 * np.exp(-t * 30) / 12) * (1 + 0.005 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t * 5 - 0.6, 0, 1))
    say = lambda u: np.clip(np.sin(np.pi * np.minimum(u / max(dur, 0.15), 1.0)) * 1.3, 0, 1)  # noqa: E731
    out = sum(_swept(f, n, sr, _vowel(lambda u: ((350 + 420 * say(u), 1.0, 0.5), (800 + 700 * say(u), 1.3, 0.35), (2600 + 0 * u, 0.6, 0.3), (3600 + 0 * u, 0.3, 0.3))), bend, (-0.05, 0.05)) for f in freqs)
    return (np.tanh(1.5 * out / len(freqs) ** 0.5) * _env(n, sr, 0.012, 0.3, 0.8, 0.05) * 0.7).astype(np.float32)


def whistle(sr, freqs, dur):
    """Somebody whistling the tune: nearly a pure tone, sliding into the note, with air around it."""
    n = int(max(dur, 0.15) * sr)
    t = np.arange(n) / sr
    f = freqs[0] * 2 ** (-1.5 * np.exp(-t * 35) / 12) * (1 + 0.008 * np.sin(2 * np.pi * 5.8 * t) * np.clip(t * 6 - 0.6, 0, 1))
    ph = 2 * np.pi * np.cumsum(f) / sr
    air = _filt(_noise(n, 51), sr, "bandpass", (max(200.0, freqs[0] * 0.85), min(freqs[0] * 1.25, sr * 0.45)))
    return ((np.sin(ph) + 0.06 * np.sin(2 * ph) + 0.25 * air) * _env(n, sr, 0.025, 0.2, 0.9, 0.05) * 0.5).astype(np.float32)


def organbass(sr, freqs, dur):
    """The house organ bass: hollow and percussive, a knock with a note in it."""
    n = int(max(dur, 0.12) * sr)
    t = np.arange(n) / sr
    f = freqs[0]
    x = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * d) for m, a, d in ((1, 1.0, 1), (2, 0.55, 4), (3, 0.4, 8), (4, 0.3, 12), (6, 0.35, 20), (8, 0.2, 30)))
    return (np.tanh(1.3 * x) * _env(n, sr, 0.002, 0.2, 0.6, 0.03)).astype(np.float32)


def _overtones(f, n, sr, table):
    t = np.arange(n) / sr
    return sum(a * np.sin(2 * np.pi * f * m * t + 0.7 * m) * np.exp(-t * d) for m, a, d in table if f * m < 0.45 * sr)


def partybass(sr, freqs, dur):
    """A festival bass that is in tune with any chord. Its overtones are octaves and fifths only: the fifth overtone of a
    saw is a major third, and a loud one under a minor chord sits a semitone from the chord and from who sings it."""
    n = int(dur * sr)
    x = _overtones(freqs[0], n, sr, ((1, 1.0, 0.5), (2, 0.5, 2), (3, 0.16, 5), (4, 0.16, 5)))
    return (1.21 * x * _env(n, sr, 0.004, 0.25, 0.75, 0.03)).astype(np.float32)


def snarl(sr, freqs, dur):
    """What a phone plays of that bass: its overtones from 200 to 2000 Hz, none of them a third."""
    n = int(dur * sr)
    x = _overtones(freqs[0], n, sr, ((4, 1.0, 2), (6, 0.6, 3), (8, 0.7, 4), (12, 0.4, 6), (16, 0.45, 8), (24, 0.22, 10), (32, 0.2, 12)))
    return (np.clip(0.4 * x, -1, 1) * _env(n, sr, 0.004, 0.25, 0.75, 0.03)).astype(np.float32)


def zap(sr, freqs, dur):
    """Laser: a tone falling four octaves in a blink."""
    n = int(0.28 * sr)
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * np.cumsum(180 + 3800 * np.exp(-t * 22)) / sr)
    return (np.tanh(1.5 * x) * np.exp(-t * 9) * 0.6).astype(np.float32)


# ---------------------------------------------------------------- recorded instruments

def _real(name: str, level: float, about: str, bend=None):
    """A voice that plays recorded notes. level: its RMS over a short note. bend(t) shapes the pitch of each note."""
    def voice(sr, freqs, dur, take=0):
        t = np.arange(int((dur + 0.15) * sr)) / sr
        out = [play(name, sr, f, dur, 1.0 if bend is None else bend(t), take) for f in freqs]
        n = max(map(len, out))
        return sum(np.pad(x, (0, n - len(x))) for x in out).astype(np.float32) * (level / LOUD / len(freqs) ** 0.5)
    voice.__doc__ = about
    return voice


def _scoop(semitones: float, speed: float, shake: float = 0.0):
    """Slides up into the note, then a vibrato that comes in late: how people play, and keyboards do not."""
    return lambda t: 2 ** (-semitones * np.exp(-t * speed) / 12) * (1 + shake * np.sin(2 * np.pi * 5.4 * t) * np.clip(t * 4 - 0.9, 0, 1))


piano = _real("piano", 0.276, "Concert grand.")
rhodes = _real("rhodes", 0.254, "Electric piano.")
vibes = _real("vibes", 0.26, "Vibraphone.")
marimba = _real("marimba", 0.21, "Marimba.")
kalimba = _real("kalimba", 0.24, "Thumb piano.")
steelpan = _real("steelpan", 0.236, "Steel drum.")
accordion = _real("accordion", 0.14, "Accordion.")
harmonica = _real("harmonica", 0.22, "Blues harp.", _scoop(0.7, 20, 0.004))
fiddle = _real("violin", 0.18, "Country fiddle: digs in from below.", _scoop(0.8, 30, 0.004))
strings = _real("strings", 0.5, "String section.")
choir = _real("choir", 0.234, "Choir, singing ah.")
trumpet = _real("trumpet", 0.2, "Trumpet.", _scoop(0.4, 40))
brass = _real("brass", 0.2, "Brass section.")
sax = _real("sax", 0.27, "Tenor sax.", _scoop(0.9, 26, 0.005))
flute = _real("flute", 0.225, "Flute.")
banjo = _real("banjo", 0.09, "Banjo.")
sitar = _real("sitar", 0.2, "Sitar.")
upright = _real("upright", 0.12, "Double bass, plucked.")
orchhit = _real("orchhit", 0.3, "The orchestra hit of a thousand rave records.")


def strum(sr, freqs, dur, take=0):
    """Acoustic guitar strum: chord tones spread across two octaves, slightly staggered."""
    voicing = sorted(list(freqs) + [freqs[0] * 2, freqs[-1] * 2])
    n = int((max(dur, 0.2) + 0.2) * sr)
    out = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(voicing):
        off = int(i * 0.011 * sr)
        x = play("steelguitar", sr, f, max(dur, 0.2), take=take)[: n - off]
        out[off : off + len(x)] += x
    return out * (0.09 / LOUD / len(voicing) ** 0.5)


def guitar(sr, freqs, dur, take=0):
    """Clean electric guitar, just starting to break up."""
    x = sum(play("cleanguitar", sr, f, max(dur, 0.2), take=take) for f in freqs) / len(freqs) ** 0.5
    return np.tanh(4 * x).astype(np.float32) * 0.42


def slide(sr, freqs, dur, take=0):
    """Slide guitar: glides up into its note and sings with a slow shake."""
    t = np.arange(int((max(dur, 0.25) + 0.15) * sr)) / sr
    x = sum(play("cleanguitar", sr, f, max(dur, 0.25), _scoop(2.0, 18, 0.007)(t), take) for f in freqs) / len(freqs) ** 0.5
    return np.tanh(7 * x).astype(np.float32) * 0.36


def funk(sr, freqs, dur, take=0):
    """Muted funk guitar: tight, scratchy chords through a half-open wah."""
    x = sum(play("mutedguitar", sr, f * 2, 0.09, take=take) for f in freqs) / len(freqs) ** 0.5
    return (np.tanh(3 * _filt(x, sr, "bandpass", (450, 4500))) * 0.5).astype(np.float32)


def power(sr, freqs, dur, take=0):
    """Distorted power chord (root, fifth, octave) for rock."""
    x = sum(play("distguitar", sr, freqs[0] * k, dur, take=take) for k in (1.0, 1.4983, 2.0))
    return (_filt(np.tanh(3 * x), sr, "highpass", 80) * 0.5).astype(np.float32)


def horn(sr, freqs, dur, take=0):
    """Festival horns: a real brass section on top of a driven synth blast that scoops up into the note."""
    n = int(max(dur, 0.12) * sr)
    t = np.arange(n) / sr
    bend = _scoop(1.2, 45)(t)
    synth = sum(_swept(f, n, sr, _low(lambda u: 700 + 5200 * np.minimum(1, u / 0.03) * np.exp(-u * 3.5), 0.3), bend, (-0.11, 0.0, 0.11)) for f in freqs)
    real = sum(play("brass", sr, f, max(dur, 0.12), bend, take)[:n] for f in freqs)
    return (np.tanh((0.8 * synth + 7 * real) / len(freqs) ** 0.5) * _env(n, sr, 0.006, 0.3, 0.75, 0.05) * 0.6).astype(np.float32)


def _hits(level: float, about: str, *notes: int):
    """Real percussion. Successive hits in a bar walk through `notes` (high to low), the way hands do."""
    def voice(sr, freqs, dur):
        return hit(notes[int(freqs[0]) % len(notes) if freqs else 0], sr, 0.65) * (level / LOUD)
    voice.__doc__ = about
    return voice


tom = _hits(0.3, "Tom fill, high to low.", 50, 48, 45, 41)
conga = _hits(0.2, "Congas.", 62, 63, 62, 64)
bongo = _hits(0.2, "Bongos.", 60, 60, 61, 60, 61)
timbale = _hits(0.2, "Timbales.", 65, 65, 66, 65, 66)
cowbell = _hits(0.12, "Cowbell.", 56)
agogo = _hits(0.12, "Agogo bells.", 67, 68, 67, 67, 68)
WALKING = {"tom", "conga", "bongo", "timbale", "agogo"}  # drums with more than one pitch: their "note" is the count of the hit


SAMPLED = {"piano", "rhodes", "vibes", "marimba", "kalimba", "steelpan", "accordion", "harmonica", "fiddle", "strings", "choir", "trumpet", "brass", "sax",
           "flute", "banjo", "sitar", "upright", "orchhit", "strum", "guitar", "slide", "funk", "power", "horn"}  # these can be asked for a second take


VOICES = {
    "kick": kick, "clubkick": clubkick, "partykick": partykick, "kick808": kick808, "hardkick": hardkick, "snare": snare, "clap": clap, "bigclap": bigclap, "rim": rim, "snap": snap,
    "hat": hat, "openhat": openhat, "ride": ride, "shaker": shaker, "tambourine": tambourine, "crash": crash,
    "cowbell": cowbell, "conga": conga, "clave": clave, "snareroll": snareroll, "riser": riser, "uplifter": uplifter, "impact": impact,
    "bass": bass_saw, "donk": donk, "sub": sub, "upright": upright, "reese": reese, "reversebass": reversebass, "wobble": wobble, "logdrum": logdrum,
    "pluck": pluck, "banjo": banjo, "strum": strum, "guitar": guitar, "power": power, "sitar": sitar,
    "supersaw": supersaw, "anthem": anthem, "softlead": softlead, "pad": pad, "strings": strings, "choir": choir, "brass": brass,
    "piano": piano, "warmpiano": warmpiano, "rhodes": rhodes, "organ": organ, "accordion": accordion,
    "lead": lead, "chip": chip, "fiddle": fiddle, "flute": flute, "panflute": panflute,
    "marimba": marimba, "vibes": vibes, "steelpan": steelpan, "bell": bell, "kalimba": kalimba,
    "horn": horn, "trumpet": trumpet, "orchhit": orchhit, "hoover": hoover, "acid": acid, "stab": stab, "growl": growl, "talk": talk, "sax": sax, "harmonica": harmonica,
    "slide": slide, "funk": funk, "whistle": whistle, "organbass": organbass, "partybass": partybass, "snarl": snarl, "tom": tom, "zap": zap, "bongo": bongo, "timbale": timbale, "agogo": agogo,
}
DRUMS = {"kick", "clubkick", "partykick", "ride", "hardkick", "snare", "clap", "bigclap", "snap", "rim", "hat", "openhat", "shaker", "tambourine", "crash",
         "cowbell", "conga", "clave", "tom", "zap", "bongo", "timbale", "agogo", "snareroll", "riser", "impact"}
BASS = {"bass", "partybass", "snarl", "donk", "sub", "upright", "organbass", "reese", "reversebass", "wobble", "logdrum", "kick808"}

# How instruments are grouped in menus
CATEGORIES = {
    "Drums & percussion": ["kick", "clubkick", "partykick", "kick808", "hardkick", "snare", "clap", "bigclap", "snap", "rim", "hat", "openhat", "ride", "shaker",
                           "tambourine", "crash", "cowbell", "conga", "bongo", "timbale", "agogo", "clave", "tom"],
    "Bass": ["bass", "partybass", "snarl", "donk", "sub", "upright", "organbass", "reese", "reversebass", "wobble", "logdrum"],
    "Guitars & strings": ["strum", "guitar", "power", "funk", "slide", "pluck", "banjo", "sitar", "fiddle", "strings"],
    "Keys": ["piano", "warmpiano", "rhodes", "organ", "accordion"],
    "Synths": ["supersaw", "anthem", "softlead", "pad", "lead", "stab", "orchhit", "hoover", "acid", "growl", "talk", "chip"],
    "Voices & winds": ["choir", "brass", "trumpet", "horn", "sax", "harmonica", "flute", "panflute", "whistle"],
    "Mallets & bells": ["marimba", "vibes", "kalimba", "steelpan", "bell"],
    "FX": ["riser", "uplifter", "impact", "snareroll", "zap"],
}


# What a newly added instrument plays until you edit it: (pattern, notes, octave, note length in 16ths)
DEFAULT_PARTS = {
    "partybass": ("X..X..X..X..X.X.", "R", 1, 1.2), "snarl": ("X..X..X..X..X.X.", "R", 1, 1.2),
    "clubkick": ("X...X...X...X...", "R", 2, 1), "partykick": ("X...X...X...X...", "R", 2, 1), "ride": ("x.x.x.x.x.x.x.x.", "R", 2, 1),
    "anthem": ("X..X..X..X..X.X.", "A", 4, 2), "uplifter": ("x" + "." * 63, "R", 3, 64),
    "kick": ("X...X...X...X...", "R", 2, 1), "kick808": ("X.........X.....", "R", 1, 6), "hardkick": ("X...X...X...X...", "R", 2, 1),
    "snare": ("....X.......X...", "R", 2, 1), "clap": ("....X.......X...", "R", 2, 1), "bigclap": ("....X.......X...", "R", 2, 1), "rim": ("....x.......x...", "R", 2, 1),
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
    "bell": ("x.......x.......", "A", 5, 4), "kalimba": ("x..x..x.x..x..x.", "A", 4, 2),
    "horn": ("X.....X.....X...", "C", 3, 2), "hoover": ("X.....x...x.....", "R", 4, 3), "acid": ("x.xxx.xx.xx.x.xx", "RR8R5R8", 3, 1),
    "stab": ("..X..X....X..X..", "C", 4, 1), "growl": ("X..x..X...x.x...", "R", 2, 2), "talk": ("x..x..x...x.x...", "A", 4, 2.5),
    "sax": ("x..x..x...x.x...", "A", 4, 2.5), "trumpet": ("x..x..x...x.x...", "A", 4, 2), "orchhit": ("X.......x..x....", "R", 3, 3), "harmonica": ("x...x.x...x.x...", "A", 4, 3), "slide": ("x.......x.x.....", "A", 4, 5),
    "funk": ("..x.x..x..x.x..x", "C", 3, 1), "whistle": ("x..x..x...x.x...", "A", 5, 2.5), "organbass": ("..X..X.X..X..X.X", "RR8R", 1, 1.2), "donk": ("..X..X.X..X..XX.", "RR8R", 1, 1.4),
    "tom": ("............x.xx", "R", 2, 1), "zap": ("X" + "." * 63, "R", 2, 1), "bongo": ("x.xxx.xxx.xxx.xx", "R", 2, 1), "timbale": ("..x..x.xx..x.xx.", "R", 2, 1),
    "agogo": ("x..x..x...x.x...", "R", 2, 1),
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
def _render_voice(sound: str, sr: int, freqs: tuple[float, ...], dur_ms: int, take: int = 0) -> np.ndarray:
    if take and sound in SAMPLED:
        return VOICES[sound](sr, freqs, dur_ms / 1000.0, take)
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
    if symbol in "lmhH":  # one voice of that same chord: low, middle, high, and the low one an octave up
        three = sorted(_chord_freqs(chord, octave, "C", 0))
        return (three["lmh".index(symbol)],) if symbol != "H" else (2 * three[0],)
    if symbol in "CJ":
        # voice-lead: keep the chord inside one octave so changes move by small steps, not leaps
        low = 12 * (octave + 2) - 5
        return tuple(midi_to_hz(low + (chord.root + o - low) % 12) for o in (0, third, 7) + ((chord.seventh,) if symbol == "J" and chord.seventh else ()))
    if symbol == "A":
        arp = [0, third, 7, 12, 7, third]
        return (midi_to_hz(base + 12 + arp[arp_index % len(arp)]),)
    return (midi_to_hz(base + tones.get(symbol, 0)),)


def _in_reach(layer: Layer, freqs: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(f * 2 for f in freqs) if layer.sound in BASS and freqs[0] < LOWEST_BASS else freqs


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
WIDE = {"trumpet", "fiddle", "vibes", "marimba", "kalimba", "banjo", "accordion", "horn", "hoover", "stab", "talk", "sax", "harmonica", "slide", "funk", "supersaw", "anthem", "softlead", "pad", "strings", "choir", "pluck", "lead", "organ", "brass", "rhodes", "piano", "warmpiano",
        "strum", "guitar", "power"}  # rhythm guitars are recorded twice, one for each ear
AIRY = {"hat": 0.7, "openhat": 0.8, "ride": 0.8, "crash": 0.9, "shaker": 0.8, "tambourine": 0.8, "clap": 0.5, "bigclap": 0.4}  # cymbals fill the room; in one spot they leave the top of a mix mono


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
    left, right = (_render_voice(sound, sr, tuple(round(f * 2 ** (c / 1200), 2) for f in freqs), ms, take) for take, c in enumerate((-cents, cents)))
    k = min(len(left), len(right))
    out = np.stack([left[:k], right[:k]]) * 0.7071
    if sound in SAMPLED:  # two performances share very little; keep a solid middle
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
        rest = lambda pat, si: next((j for j in range(si + 1, 16) if pat[j] in _VEL), 16) - si  # noqa: E731, B023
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
                again = []
                if layer.sound in DRUMS:
                    freqs: tuple[float, ...] = (float(hit_no),) if layer.sound in WALKING else ()
                    dur = step_dur * 4
                else:
                    sym = layer.notes[hit_no % len(layer.notes)]
                    here = chord.at(si / 16)
                    length = layer.length or max(1.0, rest(pat, si) - 0.15)  # 0: held until the next note
                    dur = step_dur * length
                    for at, new in reversed(chord.changes()):  # a long note under two chords is two notes
                        first = int(round(16 * at))
                        if si < first < si + length - 1:
                            again.append((first, _in_reach(layer, _chord_freqs(new, layer.octave, sym, hit_no)), step_dur * (si + length - first)))
                            length = first - si
                    dur = step_dur * length
                    freqs = _in_reach(layer, _chord_freqs(here, layer.octave, sym, hit_no))
                hit_no += 1
                vel = _VEL[ch] * (1 + rng.normal(0, 0.05 * humanize) if humanize else 1.0)
                note = render_note(layer.sound, sr, freqs, dur)
                end = min(n_samples, start + note.shape[1])
                part[:, start:end] += vel * note[:, : end - start]
                times.append(t)
                for first, *what in again:
                    note, start = render_note(layer.sound, sr, *what), int(grid[first] * sr)
                    end = min(n_samples, start + note.shape[1])
                    part[:, start:end] += vel * note[:, : max(0, end - start)]
        angle = (layer.pan + 1) * np.pi / 4  # equal power: centre leaves the sound as it is
        mix += part * (np.array([[np.cos(angle)], [np.sin(angle)]], dtype=np.float32) * 2 ** 0.5 * 10 ** (layer.gain_db / 20))
        hits[layer.name] = np.array(times)
    return mix, {k: np.array(v) for k, v in hits.items()}
