"""Musical analysis: tempo, beat grid, downbeats, key and per-bar chords."""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from .audio import to_mono

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Diatonic triads (semitone offset from tonic, quality)
_MAJOR_TRIADS = [(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")]
_MINOR_TRIADS = [(0, "min"), (3, "maj"), (5, "min"), (7, "min"), (8, "maj"), (10, "maj"), (7, "maj")]

ANALYSIS_SR = 22050


@dataclass
class Chord:
    root: int  # pitch class 0-11
    quality: str  # "maj" | "min"

    @property
    def name(self) -> str:
        return NOTE_NAMES[self.root] + ("m" if self.quality == "min" else "")

    def transposed(self, semitones: int) -> "Chord":
        return Chord((self.root + semitones) % 12, self.quality)


@dataclass
class Analysis:
    bpm: float
    beats: np.ndarray  # beat times in seconds, covering the whole track
    downbeat: int  # index into `beats` of the first downbeat (4/4 assumed)
    key_root: int
    mode: str  # "major" | "minor"
    chords: list[Chord] = field(default_factory=list)  # one per bar, starting at `downbeat`
    duration: float = 0.0

    @property
    def key(self) -> str:
        return f"{NOTE_NAMES[self.key_root]} {self.mode}"

    def bars(self) -> list[np.ndarray]:
        """Beat times for each full bar: arrays of 5 times (4 beats + the next bar's start)."""
        b = self.beats
        return [b[i : i + 5] for i in range(self.downbeat, len(b) - 4, 4)]

    def summary(self) -> dict:
        return {
            "bpm": round(self.bpm, 1),
            "key": self.key,
            "duration_sec": round(self.duration, 1),
            "bars": len(self.bars()),
            "chords": " ".join(c.name for c in self.chords[:16]) + (" ..." if len(self.chords) > 16 else ""),
        }


def extend_grid(beats: np.ndarray, duration: float, fallback_bpm: float = 120.0) -> np.ndarray:
    """Extend a detected beat list backwards to 0 and forwards past the end at the local period."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 2:
        period = 60.0 / fallback_bpm
        return np.arange(0.0, duration + 4 * period, period)
    head_p = float(np.median(np.diff(beats[:8])))
    tail_p = float(np.median(np.diff(beats[-8:])))
    head = np.arange(beats[0] - head_p, -1e-9, -head_p)[::-1]
    tail = np.arange(beats[-1] + tail_p, duration + 5 * tail_p, tail_p)
    return np.concatenate([head, beats, tail])


def _estimate_key(chroma: np.ndarray) -> tuple[int, str]:
    profile = chroma.sum(axis=1)
    best = (-np.inf, 0, "major")
    for root in range(12):
        for mode, template in (("major", _MAJOR), ("minor", _MINOR)):
            score = np.corrcoef(profile, np.roll(template, root))[0, 1]
            if score > best[0]:
                best = (score, root, mode)
    return best[1], best[2]


def _bar_chords(chroma: np.ndarray, frame_times: np.ndarray, bars: list[np.ndarray], key_root: int, mode: str) -> list[Chord]:
    triads = _MAJOR_TRIADS if mode == "major" else _MINOR_TRIADS
    candidates = [Chord((key_root + off) % 12, q) for off, q in triads]
    chords: list[Chord] = []
    prev = candidates[0]
    for bar in bars:
        sel = (frame_times >= bar[0]) & (frame_times < bar[-1])
        if not sel.any():
            chords.append(prev)
            continue
        c = chroma[:, sel].mean(axis=1)
        best, best_score = prev, -np.inf
        for ch in candidates:
            third = 4 if ch.quality == "maj" else 3
            score = 1.2 * c[ch.root] + c[(ch.root + third) % 12] + c[(ch.root + 7) % 12]
            if ch.root == prev.root:
                score += 0.05  # slight stickiness avoids flicker
            if score > best_score:
                best, best_score = ch, score
        chords.append(best)
        prev = best
    return chords


def analyze(y: np.ndarray, sr: int) -> Analysis:
    mono = to_mono(y)
    if sr != ANALYSIS_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR)
    asr = ANALYSIS_SR
    duration = len(mono) / asr
    hop = 512

    onset_env = librosa.onset.onset_strength(y=mono, sr=asr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=asr, hop_length=hop)
    bpm = float(np.atleast_1d(tempo)[0]) or 120.0
    detected = librosa.frames_to_time(beat_frames, sr=asr, hop_length=hop)
    beats = extend_grid(detected, duration, bpm)
    if len(detected) >= 2:
        bpm = 60.0 / float(np.median(np.diff(detected)))

    # Downbeat: the beat phase (mod 4) with the most low-frequency onset energy (kick drums).
    low_env = librosa.onset.onset_strength(y=mono, sr=asr, hop_length=hop, fmax=200, n_mels=32)
    beat_idx = np.clip(librosa.time_to_frames(beats, sr=asr, hop_length=hop), 0, len(low_env) - 1)
    strengths = low_env[beat_idx]
    downbeat = int(np.argmax([strengths[p::4].sum() for p in range(4)]))

    harmonic = librosa.effects.harmonic(mono, margin=2.0)
    # Start at C2 so kick-drum thumps (40-60 Hz) don't read as notes; no per-frame
    # normalisation so quiet frames (silence, lone drum hits) carry little weight.
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=asr, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=6, norm=None)
    key_root, mode = _estimate_key(chroma)
    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=asr, hop_length=hop)

    a = Analysis(bpm=bpm, beats=beats, downbeat=downbeat, key_root=key_root, mode=mode, duration=duration)
    a.chords = _bar_chords(chroma, frame_times, a.bars(), key_root, mode)
    return a


def retime(a: Analysis, rate: float, semitones: int = 0, beat_mult: float = 1.0) -> Analysis:
    """Return the analysis as it applies after a tempo change by `rate` and pitch shift.

    beat_mult re-interprets the pulse: 2.0 treats the song as double time (inserts beats
    between detected ones), 0.5 as half time (keeps every other beat).
    """
    beats = a.beats / rate
    downbeat = a.downbeat
    chords = list(a.chords)
    if beat_mult == 2.0:
        mids = (beats[:-1] + beats[1:]) / 2
        merged = np.empty(len(beats) + len(mids))
        merged[0::2], merged[1::2] = beats, mids
        beats, downbeat = merged, downbeat * 2
        chords = [c for c in chords for _ in range(2)]  # each old bar is now two bars
    elif beat_mult == 0.5:
        beats, downbeat = beats[downbeat % 2 :: 2], downbeat // 2
        chords = chords[::2]
    # Keep `chords` aligned with bars(), which start at downbeat % 4.
    extra_bars, downbeat = divmod(downbeat, 4)
    if chords and extra_bars:
        chords = [chords[0]] * extra_bars + chords
    return Analysis(
        bpm=a.bpm * rate * beat_mult,
        beats=beats,
        downbeat=downbeat,
        key_root=(a.key_root + semitones) % 12,
        mode=a.mode,
        chords=[c.transposed(semitones) for c in chords],
        duration=a.duration / rate,
    )
