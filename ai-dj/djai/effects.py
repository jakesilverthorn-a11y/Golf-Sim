"""Audio effects. Every function takes and returns stereo float32 arrays shaped (2, n)."""

from __future__ import annotations

import os
import tempfile

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from .audio import as_stereo, ffmpeg_exe, run_ffmpeg

_RUBBERBAND: bool | None = None


def _has_rubberband() -> bool:
    global _RUBBERBAND
    if _RUBBERBAND is None:
        _RUBBERBAND = False
        if ffmpeg_exe():
            out = run_ffmpeg(["-hide_banner", "-filters"], capture=True).stdout
            _RUBBERBAND = " rubberband " in out
    return _RUBBERBAND


# ---------------------------------------------------------------- tempo & pitch

def _built_in() -> bool:
    """The same stretcher as a Python package. It comes with the app on every system."""
    try:
        import pedalboard  # noqa: F401
    except Exception:
        return False
    return True


def _rubberband(y: np.ndarray, sr: int, rate: float, semitones: float, formant: str, transients: str) -> np.ndarray:
    if not _has_rubberband():
        from .warp import warp

        # by way of the beat warper: in one go this stretcher drifts, 0.1 s over a song
        src = np.append(np.arange(0, y.shape[1] / sr - 1.0, 2.0), y.shape[1] / sr)
        return warp(y, sr, src, src / rate, semitones, keep_formants=formant == "preserved", voice=transients == "smooth")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
        sf.write(src, y.T, sr, subtype="FLOAT")
        filt = (f"rubberband=tempo={rate:.6f}:pitch={2 ** (semitones / 12):.6f}"
                f":transients={transients}:formant={formant}:pitchq=quality"
                ":channels=together")  # ears stretched apart drift apart: a singer in the middle ends up everywhere
        run_ffmpeg(["-y", "-loglevel", "error", "-i", src, "-af", filt, "-c:a", "pcm_f32le", dst])  # 16 bits would cut off the peaks
        out, _ = sf.read(dst, dtype="float32", always_2d=True)
        return as_stereo(out.T)


def stretch_and_shift(y: np.ndarray, sr: int, rate: float = 1.0, semitones: float = 0.0,
                      formant: float | None = None, smooth: bool = False) -> np.ndarray:
    """Change tempo by `rate` (1.1 = 10% faster) and pitch by `semitones`, independently.

    formant: where the voice's resonances (its "size") move, in semitones. None moves them
    with the pitch (instruments; chipmunk voices); 0 keeps them put (natural-sounding voice
    pitch change); anything else sets them independently (gender/age changes).
    smooth: use soft transients (better for vocals than the drum-friendly default).

    Uses Rubber Band, through ffmpeg or as a Python package (much cleaner), otherwise librosa.
    """
    if abs(rate - 1.0) < 1e-4 and abs(semitones) < 1e-4 and not formant:
        return y
    transients = "smooth" if smooth else "crisp"
    if _has_rubberband() or _built_in():
        if formant is None or abs(formant - semitones) < 1e-4:
            return _rubberband(y, sr, rate, semitones, "shifted", transients)
        if abs(formant) < 1e-4:
            return _rubberband(y, sr, rate, semitones, "preserved", transients)
        # move everything by the formant amount, then the pitch alone by the rest
        y = _rubberband(y, sr, rate, formant, "shifted", transients)
        return _rubberband(y, sr, 1.0, semitones - formant, "preserved", transients)
    chans = []
    for ch in y:
        if abs(semitones) > 1e-4:
            ch = librosa.effects.pitch_shift(ch, sr=sr, n_steps=semitones)
        if abs(rate - 1.0) > 1e-4:
            ch = librosa.effects.time_stretch(ch, rate=rate)
        chans.append(ch)
    return np.stack(chans).astype(np.float32)


def varispeed(y: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Tape/turntable speed: tempo and pitch change together (slowed + reverb, sped up, nightcore)."""
    if abs(speed - 1.0) < 1e-4:
        return y
    return np.stack([librosa.resample(ch, orig_sr=sr * speed, target_sr=sr, res_type="soxr_hq") for ch in y]).astype(np.float32)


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


def sidechain(y: np.ndarray, sr: int, hit_times: np.ndarray, depth: float = 0.6, release: float = 0.18,
              shape: float = 0.6) -> np.ndarray:
    """EDM 'pumping': duck the signal at each kick and let it swell back over `release` seconds.

    shape under 1 springs back at once; over 1 hangs low first, for a slow, obvious breath."""
    env = np.ones(y.shape[1], dtype=np.float32)
    rel = int(release * sr)
    curve = 1 - depth * (1 - np.linspace(0, 1, rel) ** shape)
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


def club_width(y: np.ndarray, sr: int, judge: np.ndarray, limit: float = -4.0) -> np.ndarray:
    """Never wider than club records are, judged on `judge` (the drops): sides at most `limit` dB against the
    middle between 300 Hz and 5 kHz. 65 professional drops lie from -7.4 to -2.3; ours reached 0, which is
    hollow on a phone and in a club, where both speakers play the same."""
    band = lambda x: highpass(lowpass(x, sr, 5000, order=2), sr, 300, order=2)  # noqa: E731
    power = lambda x: float(np.mean(band(x[None].astype(np.float32)) ** 2)) + 1e-12  # noqa: E731
    now = 10 * np.log10(power((judge[0] - judge[1]) / 2) / power((judge[0] + judge[1]) / 2))
    return y if now <= limit else stereo_width(y, max(0.5, 10 ** ((limit - now) / 20)))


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


def master(y: np.ndarray, sr: int, target_rms_db: float = -14.0, ceiling: float = 0.93, glue: float = 2.0) -> np.ndarray:
    """Glue-compress, level to a target loudness, then soft-limit under `ceiling`."""
    y = compress(y, sr, threshold_db=-20, ratio=glue)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (target_rms_db / 20) / rms)
    # soft knee limiter: linear below 0.7*ceiling, tanh above
    knee = 0.7 * ceiling
    mag = np.abs(y)
    over = mag > knee
    y = y.copy()
    y[over] = np.sign(y[over]) * (knee + (ceiling - knee) * np.tanh((mag[over] - knee) / (ceiling - knee)))
    return y.astype(np.float32)


def true_peak(y: np.ndarray, up: int = 4) -> np.ndarray:
    """For every sample, the highest level around it, counting what a player draws between the samples."""
    n, block, edge = y.shape[1], 1 << 19, 64
    out = np.abs(y).max(axis=0)
    for i in range(0, n, block):  # in pieces: the finer copy of a whole song would not fit in memory
        a, b = max(0, i - edge), min(n, i + block + edge)
        fine = np.abs(signal.resample_poly(y[:, a:b], up, 1, axis=1)).max(axis=0).reshape(-1, up).max(axis=1)
        k = slice(i - a, i - a + min(block, n - i))
        out[i : i + block] = np.maximum(out[i : i + block], fine[k])
    return out


def limit(y: np.ndarray, sr: int, ceiling: float = 0.97, ahead: float = 0.003, release: float = 0.06) -> np.ndarray:
    """Turn loud peaks down for a moment, starting just before they arrive, instead of bending them."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    peak = true_peak(y)
    if peak.max() <= ceiling:
        return y.astype(np.float32)
    w = max(3, int(ahead * sr)) | 1
    need = np.maximum(maximum_filter1d(peak, 2 * w + 1) / ceiling, 1.0)  # how many times too loud, held around each peak
    # Recover slowly: the envelope in dB falls at an even pace after each peak (upper envelope of falling lines).
    cut = 20 * np.log10(need)
    slope = 12.0 / (release * sr) * np.arange(len(cut))
    cut = np.maximum(np.maximum.accumulate(cut + slope) - slope, 0.0)
    gain = 10 ** (-uniform_filter1d(cut, w) / 20)
    return np.clip(y * gain, -ceiling, ceiling).astype(np.float32)


# The middle one of 65 drops in two professional DJ sets: each band against the whole, in dB.
CLUB_BANDS = (30, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 14000)
CLUB_TONE = (-5.8, -7.3, -10.7, -10.9, -10.4, -12.4, -14.1, -16.1, -18.2)


# What a drop you feel is made of (between the two hardest remixes measured): the floor carries it, the middle stays clear.
# Not barer than this: on a phone, which plays nothing under 250 Hz, the drop would be quieter than the build before it.
PARTY_TONE = (-5.0, -6.4, -10.0, -10.7, -10.2, -11.9, -13.4, -16.0, -20.0)  # the middle of 101 professional drops (research/pros.json), a little darker on top


def party_tone(bright: float = 0.0) -> tuple[float, ...]:
    """PARTY_TONE with that many dB more air: a house record is darker than a festival one."""
    return tuple(x + bright * k for x, k in zip(PARTY_TONE, (0, 0, 0, 0, 0, 0.3, 0.7, 1.0, 1.0)))


def band_levels(y: np.ndarray, sr: int) -> np.ndarray:
    """Level of every CLUB_BANDS band against the whole, in dB, for the mono sum."""
    f, p = signal.welch(y.mean(axis=0) if y.ndim > 1 else y, sr, nperseg=8192)
    total = p.sum() + 1e-20
    return np.array([10 * np.log10(p[(f >= a) & (f < b)].sum() / total + 1e-9) for a, b in zip(CLUB_BANDS, CLUB_BANDS[1:])])


def match_tone(y: np.ndarray, sr: int, part: np.ndarray, strength: float = 0.75, most: float = 4.0,
               tone: tuple[float, ...] = CLUB_TONE) -> tuple[np.ndarray, np.ndarray]:
    """Lean y towards the tone of professional drops, judged on `part` (its drops). Returns (audio, dB per band)."""
    want, moves = np.array(tone), np.zeros(len(tone))
    centres = np.sqrt(np.array(CLUB_BANDS[:-1]) * np.array(CLUB_BANDS[1:]))
    start = band_levels(part, sr)
    f, p = signal.welch(part.mean(axis=0), sr, nperseg=8192)

    def shape(moves):
        sos = [np.concatenate(_biquad("peak" if i < len(moves) - 1 else "highshelf", sr, c if i < len(moves) - 1 else 7500, g,
                                      1.1 if i < len(moves) - 1 else 0.707)) for i, (c, g) in enumerate(zip(centres, moves))]
        sos = np.array(sos)
        return sos / sos[:, 3:4]

    for _ in range(12):  # neighbouring bands overlap, so close in on it
        _, h = signal.sosfreqz(shape(moves), worN=f, fs=sr)
        q = p * np.abs(h) ** 2
        now = np.array([10 * np.log10(q[(f >= a) & (f < b)].sum() / q.sum() + 1e-9) for a, b in zip(CLUB_BANDS, CLUB_BANDS[1:])])
        moves = moves + 0.5 * (start + strength * (want - start) - now)
        moves = np.clip(moves - np.median(moves), -most, most)  # only differences count; without this all bands drift down
    return signal.sosfilt(shape(moves), y, axis=-1).astype(np.float32), moves


def club_master(y: np.ndarray, sr: int, drops: list[tuple[int, int]], drop_db: float = -9.2, strength: float = 0.75,
                ceiling: float = 0.89, most: float = 0.5) -> np.ndarray:
    """Finish a dance remix: professional tone, drops at club level, the kick's punch left alone.

    drops: (first, last) samples of every drop; drop_db: how loud they end up (mono level). ceiling: MP3s come out
    a little higher than what went in, so 1 dB is left free. most: never push harder than this many dB
    beyond the level asked for; better a little quieter than flat. strength: how far to lean the tone (match_tone); 0 = done already.
    """
    if strength > 0:
        y, _ = match_tone(y, sr, np.concatenate([y[:, i:j] for i, j in drops], axis=1), strength)
    level = lambda x: 10 * np.log10(np.mean(np.concatenate([x[:, i:j] for i, j in drops], axis=1).mean(axis=0) ** 2) + 1e-12)  # noqa: E731
    before = np.ones(y.shape[1], dtype=np.float32)  # 1 outside the drops, 0 inside, with a quick fade between
    for i, j in drops:
        before[i:j] = 0
    fade = max(1, int(0.01 * sr))
    before = np.convolve(np.pad(before, fade, mode="edge"), np.ones(fade) / fade, mode="same")[fade:-fade].astype(np.float32)
    start = level(y)
    push, lost, out = drop_db - start, 0.0, y
    for _ in range(4):
        # Whatever the limiter takes from the drops the rest gives up too, or the step into the drop is gone.
        x = y * 10 ** ((push - lost * before) / 20)
        out = limit(round_peaks(x, ceiling), sr, ceiling)
        lost = max(0.0, start + push - level(out))
        push = min(push + drop_db - level(out), drop_db - start + most)
    return out


def round_peaks(y: np.ndarray, ceiling: float) -> np.ndarray:
    """Round off the very tips of drum hits, a few samples long, so the limiter has less to pull down."""
    knee, top = 0.8 * ceiling, 1.3 * ceiling
    mag = np.abs(y)
    over = mag > knee
    y = y.copy()
    y[over] = np.sign(y[over]) * (knee + (top - knee) * np.tanh((mag[over] - knee) / (top - knee)))
    return y


def pan(y_mono: np.ndarray, position: float) -> np.ndarray:
    """Equal-power pan a mono signal: -1 = left, 0 = centre, 1 = right."""
    angle = (position + 1) * np.pi / 4
    return np.stack([np.cos(angle) * y_mono, np.sin(angle) * y_mono]).astype(np.float32)


# ---------------------------------------------------------------- modulation & DJ effects

def _mod_delay(y: np.ndarray, sr: int, base: float, depth: float, rate: float, phase: float = 0.0) -> np.ndarray:
    """Read y through a delay that wobbles: base +/- depth seconds at `rate` Hz."""
    n = y.shape[-1]
    idx = np.arange(n, dtype=np.float64)
    d = (base + depth * np.sin(2 * np.pi * rate * idx / sr + phase)) * sr
    return np.interp(idx - d, idx, y, left=0.0).astype(np.float32)


def chorus(y: np.ndarray, sr: int, mix: float = 0.5) -> np.ndarray:
    wet = np.stack([
        _mod_delay(y[0], sr, 0.022, 0.004, 0.8) + _mod_delay(y[0], sr, 0.028, 0.003, 0.55, 1.0),
        _mod_delay(y[1], sr, 0.025, 0.004, 0.7, 2.0) + _mod_delay(y[1], sr, 0.019, 0.003, 0.6, 3.0),
    ]) / 2
    return ((1 - mix * 0.5) * y + mix * wet).astype(np.float32)


def flanger(y: np.ndarray, sr: int, mix: float = 0.5, rate: float = 0.25) -> np.ndarray:
    wet = np.stack([_mod_delay(y[c], sr, 0.003, 0.0025, rate, c * 0.5) for c in range(2)])
    return ((y + mix * wet) / (1 + mix * 0.5)).astype(np.float32)


def phaser(y: np.ndarray, sr: int, mix: float = 0.6, rate: float = 0.3) -> np.ndarray:
    """Sweeping notches (a spectral phaser: moving notches at non-harmonic spacing)."""
    n_fft, hop = 2048, 512
    out = []
    for c in range(2):
        X = librosa.stft(y[c], n_fft=n_fft, hop_length=hop)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)[:, None]
        t = np.arange(X.shape[1]) * hop / sr
        base = 300 * (8 ** (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + c * 0.8)))[None, :]
        gain = np.ones_like(np.abs(X))
        for k in (1.0, 2.3, 4.2, 7.1):
            fk = base * k
            gain *= 1 - mix * np.exp(-(((freqs - fk) / (0.18 * fk)) ** 2))
        out.append(librosa.istft(X * gain, hop_length=hop, length=y.shape[1]))
    return np.stack(out).astype(np.float32)


def tremolo(y: np.ndarray, sr: int, rate: float, depth: float = 0.6) -> np.ndarray:
    t = np.arange(y.shape[1]) / sr
    return (y * (1 - depth * (0.5 - 0.5 * np.cos(2 * np.pi * rate * t)))).astype(np.float32)


def gate(y: np.ndarray, sr: int, step_times: np.ndarray, pattern: str = "x.xx.x.xx.xxx.x.", depth: float = 0.9) -> np.ndarray:
    """Trance gate: chop the sound on/off in a 16th-note pattern locked to the beat grid."""
    env = np.full(y.shape[1], 1 - depth, dtype=np.float32)
    for i in range(len(step_times) - 1):
        if pattern[i % len(pattern)] == "x":
            a, b = int(step_times[i] * sr), int(step_times[i + 1] * sr)
            if a >= len(env):
                break
            b = min(b, len(env))
            k = b - a
            if k > 8:
                ramp = min(k // 4, int(0.004 * sr))
                seg = np.ones(k, dtype=np.float32)
                seg[:ramp] = np.linspace(0, 1, ramp)
                seg[-ramp:] = np.linspace(1, 0, ramp)
                env[a:b] = np.maximum(env[a:b], (1 - depth) + depth * seg)
    return y * env


def autopan(y: np.ndarray, sr: int, rate: float, depth: float = 0.8) -> np.ndarray:
    t = np.arange(y.shape[1]) / sr
    p = depth * np.sin(2 * np.pi * rate * t)
    mid = y.mean(axis=0)
    angle = (p + 1) * np.pi / 4
    side = (y[0] - y[1]) / 2
    return np.stack([np.cos(angle) * mid * 1.41 + side, np.sin(angle) * mid * 1.41 - side]).astype(np.float32)


def eight_d(y: np.ndarray, sr: int, period: float = 8.0) -> np.ndarray:
    """'8D audio': the music circles your head (pan + far-ear darkening + small delay). Use headphones."""
    n = y.shape[1]
    t = np.arange(n) / sr
    az = 2 * np.pi * t / period
    mid = y.mean(axis=0)
    dark = lowpass(mid[None, :], sr, 2500, order=2)[0]
    left_gain = 0.5 + 0.5 * np.sin(az)
    right_gain = 1 - left_gain
    itd = 0.0006 * sr * np.cos(az)  # interaural time difference
    idx = np.arange(n, dtype=np.float64)
    l = left_gain * mid + (1 - left_gain) * 0.6 * dark
    r = right_gain * np.interp(idx - itd, idx, mid) + (1 - right_gain) * 0.6 * np.interp(idx - itd, idx, dark)
    out = np.stack([l, r]).astype(np.float32)
    return reverb(out, sr, size=2.0, mix=0.18)


def tape_stop(y: np.ndarray, sr: int, seconds: float = 1.5) -> np.ndarray:
    """The end of the track slows to a halt like a turntable being switched off."""
    n = y.shape[1]
    k = min(n, int(seconds * sr))
    if k < 10:
        return y
    start = n - k
    speed = np.linspace(1, 0, k) ** 1.5
    pos = start + np.cumsum(speed)
    idx = np.arange(n, dtype=np.float64)
    out = y.copy()
    env = np.sqrt(speed)  # a stopping platter also fades out (no stuck DC at the end)
    for c in range(2):
        out[c, start:] = np.interp(pos, idx, y[c]) * env
    return out


def stutter(y: np.ndarray, sr: int, bars: list[np.ndarray], every: int = 8) -> np.ndarray:
    """Beat-repeat glitch: the last beat of every Nth bar is replaced by rapid repeats of its first 16th."""
    out = y.copy()
    for i, bar in enumerate(bars):
        if (i + 1) % every:
            continue
        b0, b1 = bar[3], bar[4]
        a, e = int(b0 * sr), int(b1 * sr)
        if e > y.shape[1] or e - a < 64:
            continue
        chunk = y[:, a : a + (e - a) // 4].copy()
        reps = int(np.ceil((e - a) / chunk.shape[1]))
        tiled = np.tile(chunk, reps)[:, : e - a]
        fade = np.ones(chunk.shape[1])
        f = min(64, chunk.shape[1] // 4)
        fade[-f:] = np.linspace(1, 0, f)
        tiled *= np.tile(fade, reps)[: e - a]
        out[:, a:e] = tiled
    return out


def reverse(y: np.ndarray) -> np.ndarray:
    return y[:, ::-1].copy()


def cut_filters(y: np.ndarray, sr: int, low_cut: float = 0.0, high_cut: float = 0.0) -> np.ndarray:
    if low_cut and low_cut > 20:
        y = highpass(y, sr, low_cut, order=2)
    if high_cut and high_cut < sr / 2 - 200:
        y = lowpass(y, sr, high_cut, order=2)
    return y
