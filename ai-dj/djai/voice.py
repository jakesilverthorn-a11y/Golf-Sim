"""Voice changing: everything here works on the isolated vocal stem.

Character presets (deeper, higher, child, giant, robot...), pitch & formant control,
auto-tune that snaps to the song's key, harmonies that follow the key, choir, doubling,
vocoder (the voice "plays" synth chords), whisper, and radio/telephone/megaphone colours.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy import ndimage

from . import effects as fx
from .analysis import Analysis

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)


@dataclass
class VoiceOptions:
    preset: str = "natural"  # see PRESETS
    level: float = 1.0  # 0 removes the vocals (karaoke); 1 = as recorded
    pitch: float | None = None  # semitones; None = the preset's
    formant: float | None = None  # semitones; None = the preset's
    autotune: float = 0.0  # 0 off .. 1 hard robotic snap
    harmony: str = "none"  # none | third | fifth | octave_up | octave_down | thirds_fifths | choir
    harmony_level: float = 0.5
    double: bool = False  # double-tracked width
    reverb: float = 0.0
    echo: float = 0.0
    colour: str = "none"  # none | telephone | radio | megaphone | underwater | lofi
    extra: dict = field(default_factory=dict)

    @property
    def active(self) -> bool:
        p = PRESETS.get(self.preset, {})
        return bool(
            self.preset != "natural" or self.pitch or self.formant or self.autotune or self.harmony != "none"
            or self.double or self.reverb or self.echo or self.colour != "none" or p.get("pitch") or p.get("effect")
        )


# pitch/formant in semitones; effect is a special processor
PRESETS: dict[str, dict] = {
    "natural": {"label": "Natural"},
    "deeper": {"label": "Deeper", "pitch": -3, "formant": -2},
    "higher": {"label": "Higher", "pitch": 3, "formant": 2},
    "masculine": {"label": "Masculine", "pitch": -5, "formant": -3},
    "feminine": {"label": "Feminine", "pitch": 5, "formant": 3},
    "child": {"label": "Child", "pitch": 6, "formant": 5},
    "chipmunk": {"label": "Chipmunk", "pitch": 8, "formant": None},
    "giant": {"label": "Giant", "pitch": -8, "formant": -7},
    "demon": {"label": "Demon", "pitch": -12, "formant": -6, "effect": "demon"},
    "robot": {"label": "Robot", "effect": "robot"},
    "tpain": {"label": "Auto-tune (hard)", "autotune": 1.0},
    "pop_tune": {"label": "Pop polish", "autotune": 0.55, "double": True, "reverb": 0.15},
    "alien": {"label": "Alien", "pitch": 4, "formant": 7, "effect": "alien"},
    "vocoder": {"label": "Vocoder", "effect": "vocoder"},
    "whisper": {"label": "Whisper", "effect": "whisper"},
    "choir": {"label": "Choir", "harmony": "choir", "reverb": 0.3},
    "angelic": {"label": "Angelic", "pitch": 2, "formant": 2, "harmony": "octave_up", "reverb": 0.4},
    "telephone": {"label": "Telephone", "colour": "telephone"},
    "radio": {"label": "Old radio", "colour": "radio"},
    "megaphone": {"label": "Megaphone", "colour": "megaphone"},
    "stadium": {"label": "Stadium", "double": True, "reverb": 0.45, "echo": 0.2},
}

HARMONIES = ("none", "third", "fifth", "octave_up", "octave_down", "thirds_fifths", "choir")
COLOURS = ("none", "telephone", "radio", "megaphone", "underwater", "lofi")


# ---------------------------------------------------------------- core DSP

def shift_curve(x: np.ndarray, sr: int, semitones: np.ndarray | float, window: float = 0.04) -> np.ndarray:
    """Pitch-shift a mono signal by a (possibly time-varying) number of semitones.

    A two-tap delay-line ("Doppler") shifter: cheap, follows fast changes, keeps timing.
    Best for corrections of a few semitones (auto-tune, harmonies, detune).
    """
    n = len(x)
    st = np.broadcast_to(np.asarray(semitones, dtype=np.float64), (n,))
    ratio = 2.0 ** (st / 12.0)
    w = window * sr
    phase = np.mod(np.cumsum(1.0 - ratio) / w, 1.0)
    idx = np.arange(n, dtype=np.float64)
    out = np.zeros(n)
    for ph in (phase, np.mod(phase + 0.5, 1.0)):
        gain = np.sin(np.pi * ph) ** 2
        out += gain * np.interp(idx - ph * w, idx, x, left=0.0)
    # compensate the average w/2 delay so the voice stays on the beat
    lag = int(w / 2)
    return np.concatenate([out[lag:], np.zeros(lag)]).astype(np.float32)


def track_pitch(vocals: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Melody of the vocal: (midi note per frame or nan, frame times, hop in samples at sr)."""
    asr = 11025
    mono = librosa.resample(vocals.mean(axis=0) if vocals.ndim == 2 else vocals, orig_sr=sr, target_sr=asr)
    hop = 256
    f0, voiced, _ = librosa.pyin(mono, fmin=65, fmax=1050, sr=asr, frame_length=1024, hop_length=hop)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
    times = librosa.frames_to_time(np.arange(len(midi)), sr=asr, hop_length=hop)
    return midi, times, int(round(hop * sr / asr))


def snap_to_scale(midi: np.ndarray, key_root: int, mode: str) -> np.ndarray:
    """Nearest note of the key's scale for every (non-nan) pitch."""
    scale = np.array(MAJOR_SCALE if mode == "major" else MINOR_SCALE)
    out = np.full_like(midi, np.nan)
    ok = ~np.isnan(midi)
    rel = midi[ok] - key_root
    octave = np.floor(rel / 12)
    within = rel - 12 * octave
    cands = np.concatenate([scale, [12]])
    nearest = cands[np.argmin(np.abs(within[:, None] - cands[None, :]), axis=1)]
    out[ok] = key_root + 12 * octave + nearest
    return out


def diatonic_step(notes: np.ndarray, key_root: int, mode: str, steps: int) -> np.ndarray:
    """Move scale notes `steps` scale degrees (2 = a third above, 4 = a fifth above)."""
    scale = list(MAJOR_SCALE if mode == "major" else MINOR_SCALE)
    out = np.full_like(notes, np.nan)
    ok = ~np.isnan(notes)
    for i in np.flatnonzero(ok):
        rel = int(round(notes[i])) - key_root
        octave, pc = divmod(rel, 12)
        degree = scale.index(pc) if pc in scale else int(np.argmin([abs(pc - s) for s in scale]))
        d = degree + steps
        out[i] = key_root + 12 * (octave + d // 7) + scale[d % 7]
    return out


def _frames_to_samples(curve: np.ndarray, hop: int, n: int) -> np.ndarray:
    t_frames = np.arange(len(curve)) * hop
    return np.interp(np.arange(n), t_frames, curve)


def _hold_gaps(curve: np.ndarray) -> np.ndarray:
    """Fill unvoiced (nan) frames with the last voiced value so corrections don't flap."""
    out = curve.copy()
    last = 0.0
    for i, v in enumerate(out):
        if np.isnan(v):
            out[i] = last
        else:
            last = v
    return out


def autotune(vocals: np.ndarray, sr: int, a: Analysis, strength: float = 1.0, pitch_info=None) -> np.ndarray:
    """Snap the voice to the song's scale. strength 1 = instant (robotic), ~0.4 = gentle."""
    midi, _, hop = pitch_info or track_pitch(vocals, sr)
    target = snap_to_scale(midi, a.key_root, a.mode)
    corr = _hold_gaps(target - midi)
    # retune speed: 0 frames (hard) .. ~120 ms (natural)
    frame_sec = hop / sr
    tau = (1 - strength) * 0.12
    if tau > frame_sec:
        alpha = frame_sec / tau
        sm = np.empty_like(corr)
        acc = corr[0]
        for i, v in enumerate(corr):
            acc += alpha * (v - acc)
            sm[i] = acc
        corr = sm
    curve = _frames_to_samples(corr, hop, vocals.shape[1])
    return np.stack([shift_curve(ch, sr, curve) for ch in vocals])


def harmonize(vocals: np.ndarray, sr: int, a: Analysis, kind: str, pitch_info=None) -> np.ndarray:
    """Backing harmonies that follow the key (a third above is a 3 or 4 semitone jump depending on the note)."""
    if kind == "none":
        return np.zeros_like(vocals)
    mono = vocals.mean(axis=0)
    n = len(mono)
    fixed = {"octave_up": [12], "octave_down": [-12]}
    voices: list[tuple[np.ndarray | float, float]] = []  # (shift, pan)
    if kind in fixed:
        voices = [(fixed[kind][0], 0.0)]
    else:
        midi, _, hop = pitch_info or track_pitch(vocals, sr)
        snapped = snap_to_scale(midi, a.key_root, a.mode)
        steps = {"third": [2], "fifth": [4], "thirds_fifths": [2, 4], "choir": [2, 4, -3]}[kind]
        pans = [-0.6, 0.6, 0.0]
        for i, s in enumerate(steps):
            curve = _frames_to_samples(_hold_gaps(diatonic_step(snapped, a.key_root, a.mode, s) - midi), hop, n)
            voices.append((curve, pans[i % 3]))
        if kind == "choir":
            voices.append((-12.0, 0.0))
    out = np.zeros_like(vocals)
    for shift, pan in voices:
        v = shift_curve(mono, sr, shift)
        out += fx.pan(v, pan) / np.sqrt(len(voices))
    if kind == "choir":
        out = chorus_voices(out, sr, copies=3)
    return out.astype(np.float32)


def chorus_voices(y: np.ndarray, sr: int, copies: int = 4, cents: float = 14.0) -> np.ndarray:
    """Several slightly detuned, slightly late copies, spread across the stereo field."""
    mono = y.mean(axis=0)
    out = np.zeros_like(y)
    rng = np.random.default_rng(5)
    for i in range(copies):
        det = rng.uniform(-cents, cents) / 100
        delay = int(rng.uniform(0.012, 0.040) * sr)
        v = shift_curve(mono, sr, det, window=0.05)
        v = np.concatenate([np.zeros(delay), v[: len(v) - delay]])
        out += fx.pan(v, -0.8 + 1.6 * i / max(1, copies - 1))
    return (out / np.sqrt(copies)).astype(np.float32)


def double_track(y: np.ndarray, sr: int) -> np.ndarray:
    mono = y.mean(axis=0)
    left = shift_curve(mono, sr, 0.09, window=0.05)
    right = shift_curve(mono, sr, -0.09, window=0.05)
    d = int(0.018 * sr)
    right = np.concatenate([np.zeros(d), right[:-d]])
    return (0.6 * y + 0.55 * np.stack([left, right])).astype(np.float32)


def _stft_pair(x: np.ndarray, n_fft: int = 2048, hop: int = 512):
    return librosa.stft(x, n_fft=n_fft, hop_length=hop)


def _envelope(mag: np.ndarray, bins: int = 12) -> np.ndarray:
    """Smooth a magnitude spectrogram across frequency: keeps vowels/formants, drops pitch."""
    return ndimage.uniform_filter1d(mag, size=bins, axis=0) + 1e-7


def vocoder(vocals: np.ndarray, sr: int, carrier: np.ndarray) -> np.ndarray:
    """Imprint the voice's formants onto a synth carrier (classic talk-box / Daft Punk sound)."""
    out = []
    for c in range(2):
        V = _stft_pair(vocals[c])
        C = _stft_pair(carrier[c])
        env_v = _envelope(np.abs(V))
        env_c = _envelope(np.abs(C))
        Y = C / env_c * env_v
        out.append(librosa.istft(Y, hop_length=512, length=vocals.shape[1]))
    return np.stack(out).astype(np.float32)


def whisper(vocals: np.ndarray, sr: int) -> np.ndarray:
    """Replace the voiced tone with breath noise shaped by the vowels."""
    rng = np.random.default_rng(9)
    out = []
    for c in range(2):
        V = _stft_pair(vocals[c])
        env = _envelope(np.abs(V), bins=18)
        if c == 0:
            breath = rng.random(V.shape)  # one breath, heard by both ears with small differences: close, not all around
        phase = np.exp(2j * np.pi * (breath + 0.1 * (rng.random(V.shape) - 0.5)))
        out.append(librosa.istft(env * phase, hop_length=512, length=vocals.shape[1]))
    y = fx.highpass(np.stack(out).astype(np.float32), sr, 350)
    return y


def robot(vocals: np.ndarray, sr: int, a: Analysis, pitch_info=None) -> np.ndarray:
    """Flatten the melody onto the key's root, then add a metallic ring."""
    midi, _, hop = pitch_info or track_pitch(vocals, sr)
    ok = ~np.isnan(midi)
    centre = np.nanmedian(midi) if ok.any() else 60.0
    target = a.key_root + 12 * np.round((centre - a.key_root) / 12)
    corr = _hold_gaps(np.where(ok, target - midi, np.nan))
    curve = _frames_to_samples(corr, hop, vocals.shape[1])
    flat = np.stack([shift_curve(ch, sr, curve) for ch in vocals])
    t = np.arange(flat.shape[1]) / sr
    ring = flat * (0.55 + 0.45 * np.sin(2 * np.pi * 55 * t))
    d = int(0.006 * sr)
    comb = ring.copy()
    comb[:, d:] += 0.6 * ring[:, :-d]
    return fx.saturate(comb, 1.5).astype(np.float32)


def colour(y: np.ndarray, sr: int, kind: str) -> np.ndarray:
    if kind == "telephone":
        return fx.saturate(fx.bandpass(y, sr, 400, 3200), 2.5)
    if kind == "radio":
        return fx.vinyl(fx.saturate(fx.bandpass(y, sr, 250, 4500), 1.8), sr, amount=0.3, wow=0.2)
    if kind == "megaphone":
        return fx.saturate(fx.eq(fx.bandpass(y, sr, 500, 4000), sr, mid_db=8, mid_freq=1800), 5.0)
    if kind == "underwater":
        return fx.lowpass(y, sr, 600)
    if kind == "lofi":
        return fx.lowpass(fx.bitcrush(y, sr, 10, 11025), sr, 4500)
    return y


# ---------------------------------------------------------------- the whole chain

def follows_notes(opts: VoiceOptions) -> bool:
    """Whether this voice lands on the notes of the scale, so that the song must be tuned to them."""
    p = PRESETS.get(opts.preset, {})
    harmony = opts.harmony if opts.harmony != "none" else p.get("harmony", "none")
    return bool(opts.autotune or p.get("autotune") or harmony in ("third", "fifth", "thirds_fifths", "choir") or p.get("effect") in ("robot", "vocoder"))


def process(vocals: np.ndarray, sr: int, a: Analysis, opts: VoiceOptions, carrier: np.ndarray | None = None,
            progress=None) -> np.ndarray:
    """Apply a VoiceOptions to the vocal stem. `a` is the analysis of the (re-timed) song."""
    say = progress or (lambda m: None)
    if opts.preset not in PRESETS:
        raise ValueError(f"unknown voice '{opts.preset}'. Choose from: {', '.join(PRESETS)}")
    p = PRESETS[opts.preset]
    pitch = opts.pitch if opts.pitch is not None else p.get("pitch", 0)
    formant = opts.formant if opts.formant is not None else p.get("formant", 0 if pitch else None)
    autotune_amt = opts.autotune or p.get("autotune", 0.0)
    harmony = opts.harmony if opts.harmony != "none" else p.get("harmony", "none")
    double = opts.double or p.get("double", False)
    reverb = opts.reverb or p.get("reverb", 0.0)
    colour_kind = opts.colour if opts.colour != "none" else p.get("colour", "none")
    effect = p.get("effect")
    y = vocals

    if pitch or formant:
        say(f"voice: pitch {pitch:+g} st, formant {('with pitch' if formant is None else f'{formant:+g} st')}")
        y = fx.stretch_and_shift(y, sr, 1.0, pitch, formant=formant, smooth=True)
    key = a  # snapping always uses the song's key, even after a voice pitch change

    needs_pitch = autotune_amt or harmony in ("third", "fifth", "thirds_fifths", "choir") or effect == "robot"
    info = None
    if needs_pitch:
        say("voice: tracking the melody")
        info = track_pitch(y, sr)
    if autotune_amt:
        say(f"voice: auto-tune {autotune_amt:.0%}")
        y = autotune(y, sr, key, autotune_amt, pitch_info=info)
        if info is not None:  # harmonies should follow the corrected melody
            info = (snap_to_scale(info[0], key.key_root, key.mode), info[1], info[2])
    if effect == "robot":
        say("voice: robot")
        y = robot(y, sr, key, pitch_info=info)
    elif effect == "vocoder":
        say("voice: vocoder")
        if carrier is None:
            raise ValueError("vocoder needs a synth carrier")
        y = vocoder(y, sr, carrier)
    elif effect == "whisper":
        say("voice: whisper")
        y = whisper(y, sr)
    elif effect == "demon":
        dist = fx.saturate(y, 3.0)
        sub = fx.stretch_and_shift(vocals, sr, 1.0, -12, formant=-8, smooth=True)
        y = 0.7 * dist + 0.5 * sub
    elif effect == "alien":
        t = np.arange(y.shape[1]) / sr
        y = 0.5 * y + 0.5 * y * np.sin(2 * np.pi * 180 * t)
        y = fx.delay(y, sr, 0.09, feedback=0.4, mix=0.3)

    if harmony != "none":
        say(f"voice: harmony ({harmony.replace('_', ' ')})")
        y = y + opts.harmony_level * harmonize(y, sr, key, harmony, pitch_info=info)
    if double:
        y = double_track(y, sr)
    if colour_kind != "none":
        y = colour(y, sr, colour_kind)
    if opts.echo or p.get("echo"):
        y = fx.delay(y, sr, 0.75 * 60 / max(a.bpm, 1), feedback=0.35, mix=opts.echo or p.get("echo", 0))
    if reverb:
        y = fx.reverb(y, sr, size=2.4, mix=reverb, predelay=0.04)
    # keep the voice at the same loudness as before processing
    before = np.sqrt(np.mean(vocals ** 2)) + 1e-9
    after = np.sqrt(np.mean(y ** 2)) + 1e-9
    return (y * min(4.0, before / after)).astype(np.float32)
