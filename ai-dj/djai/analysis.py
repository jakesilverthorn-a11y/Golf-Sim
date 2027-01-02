"""Musical analysis: tempo, beat grid, downbeats, key and per-bar chords."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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
EIGHTH = 1 / 8  # of a bar
SURE_PUSH = 0.12  # how much better the chords must fit an eighth for the change to move there
HOLD = 0.10  # how sure the listener must be to hear a new chord in the middle of a bar


@dataclass
class Chord:
    root: int  # pitch class 0-11
    quality: str  # "maj" | "min"
    seventh: int | None = None  # semitones above the root, for styles that play richer chords
    then: "Chord | None" = None  # the chord of the second half of the bar, where it is another one
    cut: float = field(default=0.5, compare=False)  # where in the bar `then` takes over: many songs are an eighth ahead of the middle
    early: bool = field(default=False, compare=False)  # it comes in an eighth before its own bar does
    ahead: "Chord | None" = field(default=None, compare=False)  # the next bar's chord, where that one is early (see look_ahead)

    @property
    def name(self) -> str:
        return NOTE_NAMES[self.root] + ("m" if self.quality == "min" else "") + (f"/{self.then.name}" if self.then else "")

    @property
    def triad(self) -> set[int]:
        """Its three notes, as pitch classes."""
        return {(self.root + o) % 12 for o in (0, 4 if self.quality == "maj" else 3, 7)}

    def at(self, part: float) -> "Chord":
        """The chord sounding at this point of the bar (0 to 1)."""
        return [c for at, c in self.changes() if at <= part][-1]

    def changes(self) -> list[tuple[float, "Chord"]]:
        """Every chord of the bar and where in it that one starts."""
        return [(0.0, self)] + ([(self.cut, self.then)] if self.then else []) + ([(1 - EIGHTH, self.ahead)] if self.ahead else [])

    def transposed(self, semitones: int) -> "Chord":
        up = lambda c: c.transposed(semitones) if c else None  # noqa: E731
        return replace(self, root=(self.root + semitones) % 12, then=up(self.then), ahead=up(self.ahead))


@dataclass
class Analysis:
    bpm: float
    beats: np.ndarray  # beat times in seconds, covering the whole track
    downbeat: int  # index into `beats` of the first downbeat (4/4 assumed)
    key_root: int
    mode: str  # "major" | "minor"
    chords: list[Chord] = field(default_factory=list)  # one per bar, starting at `downbeat`
    duration: float = 0.0
    meter: int = 4  # beats per bar as heard (3 = waltz time)
    pair: int = 0  # counted at half speed, a new bar starts on the first (0) or second (1) of two old bars
    rough: bool = False  # the good beat detector could not be fetched; not worth remembering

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


def _bar_chords(chroma: np.ndarray, frame_times: np.ndarray, bars: list[np.ndarray], key_root: int, mode: str,
                bass_chroma: np.ndarray | None = None) -> list[Chord]:
    """The chord of every bar, or two where it changes in the middle: the most plausible *sequence* (Viterbi).

    All 24 major/minor triads can occur, but chords that belong to the key are favoured, and
    changing chord has a small cost, so passing notes and melody don't cause flicker.
    The bass line, when we have it separately, says which note is the root.
    """
    triads = {((key_root + off) % 12, q) for off, q in (_MAJOR_TRIADS if mode == "major" else _MINOR_TRIADS)}
    states = [Chord(r, q) for q in ("maj", "min") for r in range(12)]
    templates = np.zeros((24, 12))
    for i, ch in enumerate(states):
        for off, w in ((0, 1.0), (4 if ch.quality == "maj" else 3, 0.9), (7, 0.8)):
            templates[i, (ch.root + off) % 12] = w
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    prior = np.array([0.0 if (c.root, c.quality) in triads else -0.14 for c in states])

    def bar_vec(C, bar):
        sel = (frame_times >= bar[0]) & (frame_times < bar[-1])
        v = C[:, sel].mean(axis=1) if sel.any() else np.zeros(12)
        return v

    if not bars:
        return []
    bars = [h for b in bars for h in ((b[0], b[2]), (b[2], b[-1]))]
    raw = np.array([bar_vec(chroma, b) for b in bars])
    level = np.linalg.norm(raw, axis=1)
    vecs = raw / np.maximum(level[:, None], 1e-9)
    score = vecs @ templates.T + prior
    if bass_chroma is not None:
        braw = np.array([bar_vec(bass_chroma, b) for b in bars])
        bl = np.linalg.norm(braw, axis=1)
        bv = braw / np.maximum(bl[:, None], 1e-9)
        sure = np.clip(bl / (np.median(bl) + 1e-9), 0, 1)[:, None]
        for i, ch in enumerate(states):
            score[:, i] += 0.35 * sure[:, 0] * bv[:, ch.root]
    score *= np.clip(level / (np.median(level) + 1e-9), 0.05, 1)[:, None]  # near-silent bars follow their neighbours
    stay = (0.04, HOLD)  # over a bar line, inside a bar
    dp, back = score[0].copy(), np.zeros((len(bars), 24), dtype=int)
    for t in range(1, len(bars)):
        jump = int(np.argmax(dp))
        keep = dp + stay[t % 2]
        back[t] = np.where(keep >= dp[jump], np.arange(24), jump)
        dp = np.maximum(keep, dp[jump]) + score[t]
    path = [int(np.argmax(dp))]
    for t in range(len(bars) - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    path = path[::-1]
    return [replace(states[i], then=replace(states[j]) if i != j else None) for i, j in zip(path[::2], path[1::2])]


def _chroma(mono: np.ndarray, sr: int) -> np.ndarray:
    # C2 up, so kick thumps don't read as notes; no per-frame normalisation, so quiet frames weigh little
    return librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=512, fmin=librosa.note_to_hz("C2"), n_octaves=6, norm=None)


def beat_offset(drums: np.ndarray, sr: int, beats: np.ndarray, span: float = 0.05) -> float:
    """Seconds by which the real drum hits sit after (+) or before (-) the beat times, or 0 if unclear.

    Beat detectors mark where a beat is *felt*; new drums must land where the band actually hits.
    """
    mono = to_mono(drums)
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=128, n_fft=1024)
    t = np.arange(len(env)) * 128 / sr
    beats = beats[(beats > span) & (beats < len(mono) / sr - span)]
    if len(beats) < 16 or env.max() <= 0:
        return 0.0
    lags = np.arange(-span, span + 1e-9, 0.002)
    curve = np.array([np.interp(beats + lag, t, env).mean() for lag in lags])
    i = int(np.argmax(curve))
    if curve[i] < 1.5 * env.mean() or i in (0, len(lags) - 1):  # no clear hit, or it isn't a beat offset
        return 0.0
    return float(lags[i]) - 0.004  # the onset curve itself reads 4 ms late


def _push(chords: list[Chord], music: np.ndarray, bass: np.ndarray, bars: list[np.ndarray]) -> list[Chord]:
    """On which eighth do the chords really change? Songs often get to the next one an eighth early (We Got History: A minor for three
    eighths, G for five), and a riff that waits for the middle of the bar plays the old chord against the song's new one, once in every bar.

    Every time two chords follow each other in the same place counts as one vote. Measured on seven songs, learnt from half of the
    repeats and tried on the other half: right in six, no change in the seventh."""
    n = min(len(chords), len(bars))
    if n < 4:
        return chords
    hop, heard = 256, []
    for y, low, notes in ((music, "C3", 36), (bass, "E1", 24)):
        c = np.abs(librosa.cqt(y, sr=ANALYSIS_SR, hop_length=hop, fmin=librosa.note_to_hz(low), n_bins=notes))
        folded = np.zeros((12, c.shape[1]))
        np.add.at(folded, (np.arange(notes) + librosa.note_to_midi(low)) % 12, c)
        t = np.concatenate([np.interp(np.arange(8) / 2, np.arange(len(b)), b) for b in bars[:n]] + [[bars[n - 1][-1]]])
        at = np.minimum((t * ANALYSIS_SR / hop).astype(int), c.shape[1] - 1)
        v = np.array([folded[:, i : max(i + 1, j)].mean(1) for i, j in zip(at, at[1:])])
        heard.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))

    def fits(c: Chord, i: int) -> float:  # how well a chord explains one eighth of the song
        return float(heard[0][i, sorted(c.triad)].sum() / 3**0.5 + 0.35 * heard[1][i, c.root])

    halves = [c.at(p) for c in chords[:n] for p in (0, 0.5)]
    votes: dict[tuple, list] = {}
    for k in range(1, len(halves)):
        old, new, i = halves[k - 1], halves[k], 4 * k
        key = old.root, old.quality, new.root, new.quality, k % 2
        if key[:2] != key[2:4]:  # a change an eighth earlier wins what the new chord fits better there than the old one; later, the other way round
            votes.setdefault(key, []).append((fits(new, i - 1) - fits(old, i - 1), fits(old, i) - fits(new, i)))
    out = list(chords)
    for k in range(1, len(halves)):
        old, new = halves[k - 1], halves[k]
        v = np.array(votes.get((old.root, old.quality, new.root, new.quality, k % 2), []))
        if len(v) < 4:
            continue
        move = [x.mean() > SURE_PUSH and (x > 0).mean() >= 0.6 for x in v.T]
        b = k // 2
        if k % 2 and (move[0] or move[1]):
            out[b] = replace(out[b], cut=0.5 - EIGHTH if move[0] and v[:, 0].mean() >= v[:, 1].mean() else 0.5 + EIGHTH)
        elif not k % 2 and move[0]:
            out[b] = replace(out[b], early=True)
    return out


def look_ahead(chords: list[Chord]) -> list[Chord]:
    """Let every bar know about a next chord that comes in early. Do this last, when the bars are in the order they are played."""
    alone = lambda c: replace(c, then=None, ahead=None)  # noqa: E731
    return [replace(c, ahead=alone(d) if d and d.early and alone(d) != alone(c.then or c) else None) for c, d in zip(chords, [*chords[1:], None])]


def refine_with_stems(a: Analysis, stems: dict[str, np.ndarray], sr: int) -> Analysis:
    """Re-detect key and chords without the singing and drums in the way."""
    def prep(x):
        return librosa.resample(to_mono(x), orig_sr=sr, target_sr=ANALYSIS_SR)

    music, bass, vocals = prep(stems["other"]), prep(stems["bass"]), prep(stems["vocals"])
    cm = _chroma(music, ANALYSIS_SR)
    cb = librosa.feature.chroma_cqt(y=bass, sr=ANALYSIS_SR, hop_length=512, fmin=librosa.note_to_hz("C1"), n_octaves=3, norm=None)
    cv = _chroma(vocals, ANALYSIS_SR)
    n = min(cm.shape[1], cb.shape[1], cv.shape[1])  # different octave counts can round to a frame more or less
    cm, cb, cv = cm[:, :n], cb[:, :n], cv[:, :n]
    key_root, mode = _estimate_key(cm / (cm.mean() + 1e-9) + 0.7 * cb / (cb.mean() + 1e-9) + 0.7 * cv / (cv.mean() + 1e-9))
    times = librosa.frames_to_time(np.arange(cm.shape[1]), sr=ANALYSIS_SR, hop_length=512)
    chords = _push(_bar_chords(cm + 0.5 * cb, times, a.bars(), key_root, mode, bass_chroma=cb), music, bass, a.bars())
    return replace(a, key_root=key_root, mode=mode, chords=chords, beats=a.beats + beat_offset(stems["drums"], sr, a.beats))


def smooth_beats(beats: np.ndarray, span: int = 9) -> np.ndarray:
    """Follow the band's tempo drift but not the detector's (or a player's) few-millisecond jitter."""
    n = len(beats)
    if n < 5:
        return beats
    out, half = np.empty(n), span // 2
    for i in range(n):
        lo, hi = max(0, min(i - half, n - span)), min(n, max(i + half + 1, span))
        k = np.arange(lo, hi)
        slope = np.median(np.diff(beats[lo:hi]))
        # robust line: one badly placed beat must not bend its neighbours
        resid = beats[lo:hi] - slope * k
        keep = np.abs(resid - np.median(resid)) < 0.12 * slope
        c = np.polyfit(k[keep], beats[lo:hi][keep], 1) if keep.sum() >= 3 else (slope, np.median(resid))
        out[i] = c[0] * i + c[1]
    return np.maximum.accumulate(out + np.arange(n) * 1e-6)


def _fill_beats(beats: np.ndarray) -> np.ndarray:
    """Insert beats the detector skipped and drop doubled ones, so counting in fours stays right.

    Detectors also change their mind about a fast song: 200 to the minute here, 100 there. Every
    stretch is brought to the song's usual count, or half of it would be played at double speed.
    """
    if len(beats) < 8:
        return beats
    usual = float(np.median(np.diff(beats)))
    out = [beats[0]]
    for i in range(1, len(beats)):
        near = np.diff(beats[max(0, i - 8) : i + 8])
        p = float(np.median(near))
        if 1.6 < p / usual < 2.5:
            p /= 2
        elif 0.4 < p / usual < 0.625:
            p *= 2
        gap = beats[i] - out[-1]
        if gap < 0.55 * p:
            continue
        k = int(round(gap / p))
        out += [out[-1] + gap * j / k for j in range(1, k)] if k >= 2 else []
        out.append(beats[i])
    return _bridge(np.array(out))


def _bridge(beats: np.ndarray, longest: float = 20.0) -> np.ndarray:
    """Carry a steady count across a short stretch where the detector followed a cross-rhythm instead."""
    gaps = np.diff(beats)
    odd = np.abs(gaps / np.median(gaps) - 1) > 0.15
    out, i = [beats[0]], 0
    while i < len(gaps):
        j = i
        while j < len(gaps) and odd[j]:
            j += 1
        before, after = gaps[max(0, i - 16) : i], gaps[j : j + 16]
        if j - i >= 3 and min(len(before), len(after)) >= 8 and beats[j] - beats[i] <= longest \
                and abs(np.median(before) / np.median(after) - 1) < 0.04:
            n = max(1, int(round((beats[j] - beats[i]) / np.median(np.concatenate([before, after])))))
            out += list(np.linspace(beats[i], beats[j], n + 1)[1:])
            i = j
        else:
            out.append(beats[i + 1])
            i += 1
    return np.array(out)


def analyze(y: np.ndarray, sr: int, progress=None) -> Analysis:
    mono = to_mono(y)
    if sr != ANALYSIS_SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR)
    asr = ANALYSIS_SR
    duration = len(mono) / asr
    hop = 512

    from . import beats as nn_beats
    from . import models

    detected, downs, meter, pair, rough = np.array([]), np.array([]), 4, 0, False
    if models.runtime_available():
        try:
            detected, downs, _, _ = nn_beats.track(mono, asr, progress)
        except Exception as e:  # offline before the model was ever downloaded
            rough = True
            if progress:
                progress(f"beat model unavailable ({e}); using the basic beat detector")
    if len(detected) >= 8:
        raw = _fill_beats(detected)
        beats = smooth_beats(raw)
        idx = np.array([int(np.argmin(np.abs(raw - t))) for t in downs])
        if len(idx) > 4:
            gaps = np.diff(idx)
            meter = 3 if np.mean(gaps == 3) > 0.6 else 4
        lead = beats[0] - np.median(np.diff(beats[:8])) * np.arange(1, 9)
        lead = int((lead > -1e-9).sum())
        votes = np.bincount((idx + lead) % 4, minlength=4) if len(idx) else np.array([1, 0, 0, 0])
        pairs = np.bincount((idx + lead) % 8, minlength=8)
        bpm = 60.0 / float(np.median(np.diff(beats)))
        beats = extend_grid(beats, duration, bpm)
        downbeat = int(np.argmax(votes))
        pair = int(pairs[downbeat + 4] > pairs[downbeat])
    else:
        onset_env = librosa.onset.onset_strength(y=mono, sr=asr, hop_length=hop)
        tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=asr, hop_length=hop)
        bpm = float(np.atleast_1d(tempo)[0]) or 120.0
        detected = librosa.frames_to_time(beat_frames, sr=asr, hop_length=hop)
        beats = extend_grid(smooth_beats(_fill_beats(detected)), duration, bpm)
        if len(detected) >= 2:
            bpm = 60.0 / float(np.median(np.diff(beats)))
        # Downbeat: the beat phase (mod 4) with the most low-frequency onset energy (kick drums).
        low_env = librosa.onset.onset_strength(y=mono, sr=asr, hop_length=hop, fmax=200, n_mels=32)
        beat_idx = np.clip(librosa.time_to_frames(beats, sr=asr, hop_length=hop), 0, len(low_env) - 1)
        strengths = low_env[beat_idx]
        downbeat = int(np.argmax([strengths[p::4].sum() for p in range(4)]))

    harmonic = librosa.effects.harmonic(mono, margin=2.0)
    chroma = _chroma(harmonic, asr)
    key_root, mode = _estimate_key(chroma)
    frame_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=asr, hop_length=hop)

    a = Analysis(bpm=bpm, beats=beats, downbeat=downbeat, key_root=key_root, mode=mode, duration=duration, meter=meter, pair=pair, rough=rough)
    a.chords = _bar_chords(chroma, frame_times, a.bars(), key_root, mode)
    if bpm > 210:  # nobody counts that fast: the detector took the eighths for beats (it hears Zedd's Clarity at 256)
        a = replace(retime(a, 1.0, 0, 0.5), rough=rough)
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
        chords = [h for c in chords for h in (replace(c, then=None, early=False), replace(c.then or c, early=False))]  # each old bar is now two bars
    elif beat_mult == 0.5:
        beats, downbeat = beats[downbeat % 2 :: 2], downbeat // 2 + 2 * a.pair
        one, two = chords[a.pair :: 2], chords[a.pair + 1 :: 2]  # two old bars are one new bar, with a chord for each half
        chords = [replace(c, early=False, cut=0.5, then=None if i >= len(two) or (d := replace(two[i], then=None)) == replace(c, then=None) else d) for i, c in enumerate(one)]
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
        meter=a.meter,
        pair=a.pair if beat_mult == 1.0 else 0,
    )
