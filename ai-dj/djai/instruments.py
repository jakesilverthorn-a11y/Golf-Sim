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
from .effects import pan as pan_mono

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
    x = _saw(f, n, sr)
    x = _filt(x, sr, "lowpass", min(f * 6, 1200))
    return (x * _env(n, sr, 0.004, 0.25, 0.6, 0.03)).astype(np.float32)


def sub(sr, freqs, dur):
    n = int(dur * sr)
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * freqs[0] * t) + 0.15 * np.sin(4 * np.pi * freqs[0] * t)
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
    out = _filt(out, sr, "lowpass", 5000)
    return (out * _env(n, sr, 0.005, 0.2, 0.5, 0.05) / (5 * len(freqs)) ** 0.5).astype(np.float32)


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


VOICES = {
    "kick": kick, "kick808": kick808, "snare": snare, "clap": clap, "rim": rim, "hat": hat,
    "openhat": openhat, "shaker": shaker, "tambourine": tambourine, "crash": crash,
    "bass": bass_saw, "sub": sub, "upright": upright, "pluck": pluck, "banjo": banjo,
    "strum": strum, "supersaw": supersaw, "pad": pad, "piano": piano, "rhodes": rhodes,
    "organ": organ, "power": power, "lead": lead,
}
DRUMS = {"kick", "snare", "clap", "rim", "hat", "openhat", "shaker", "tambourine", "crash"}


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
             R root, 3 third, 5 fifth, 7 seventh, 8 octave, C whole chord, A arpeggio (next chord tone).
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
    if symbol == "C":
        return tuple(midi_to_hz(base + 12 + o) for o in (0, third, 7))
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
        mono = np.zeros(n_samples, dtype=np.float32)
        times: list[float] = []
        loop_bars = len(layer.pattern) // 16
        for bi, bar in enumerate(bars):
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
                    dur = step_dur * layer.length
                hit_no += 1
                vel = _VEL[ch] * (1 + rng.normal(0, 0.05 * humanize) if humanize else 1.0)
                freqs = tuple(round(f, 2) for f in freqs)
                note = _render_voice(layer.sound, sr, freqs, max(10, int(round(dur * 100)) * 10))
                end = min(n_samples, start + len(note))
                mono[start:end] += vel * note[: end - start]
                times.append(t)
        mix += pan_mono(mono * 10 ** (layer.gain_db / 20), layer.pan)
        hits[layer.name] = np.array(times)
    return mix, {k: np.array(v) for k, v in hits.items()}
