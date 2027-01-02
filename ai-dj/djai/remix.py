"""The remix engine: rebuild a song around its vocals, the way a producer would.

  1. Everything from the original goes through one beat-accurate time map (warp.py) onto a
     perfectly steady grid, so singer, band and new parts speed up together and stay together.
  2. The song's structure (intro, verses, choruses, breakdowns) decides what plays when. New
     parts enter on phrase lines, build into the choruses and get out of the way in quiet
     sections. The song's own intro stays its own intro.
  3. Where new drums and bass play, the original drums and bass are gone; the original
     instruments sit underneath as colour instead of competing.
  4. Levels are set relative to the vocal, which stays on top - dry and close, not off in a hall.
  5. Dance remixes get the form successful club remixes of slow songs use (measured from one):
     verses with no drums at all, a chorus lifted by claps and bass but no kick, a build, a beat
     of near silence, then a drop some 10 dB louder than the verse. Twice, and out.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import effects as fx
from . import warp as wp
from . import words as lyrics
from .analysis import Chord, Analysis, beat_offset, look_ahead, retime
from .audio import fit_length
from .casts import Cast, Song, brightness, cast_of, groove_of, pick, tailor
from .genres import ANTHEM, Genre
from .palette import RHYTHMS, Kit, Palette, match_gain, pick_rhythm
from .instruments import AIRY, Layer, _chord_freqs, glide_line, render_layers, render_note, role
from .stems import _pack, _unpack
from .timing import tighten

PHRASE = 8
DJ_KIT = [
    Layer("kick", "X...X...X...X...", follow_energy=False),
    Layer("openhat", "..x...x...x...x.", gain_db=-12, follow_energy=False),
    Layer("clap", "....x.......x...", gain_db=-8, follow_energy=False),
]
SUSTAINED = {"pad", "strings", "choir", "piano", "rhodes", "organ", "strum", "guitar", "accordion", "vibes"}
BIG = {"supersaw", "anthem", "lead", "brass", "crash", "power", "chip"}
LIGHT_DRUMS = {"hat", "shaker", "tambourine", "rim", "conga", "clave", "bongo", "timbale", "agogo", "cowbell"}
KICKS = ("kick", "clubkick", "partykick", "kick808", "hardkick")

# New-part levels relative to the vocal in the loudest sections, dB: drums, bass, music
BALANCE = {"Electronic": (-0.5, 0.0, -3.5), "Hip-hop & R&B": (-0.5, -3.0, -8.0), "Latin & global": (-1.0, -4.0, -5.0),
           "Band & acoustic": (-3.0, -5.0, -3.5), "Chill": (-6.0, -7.0, -8.0)}
# How much of the original instruments stays at each level of arrangement
KEEP_ELECTRONIC = (1.0, 0.9, 0.6, 0.4)
KEEP_BAND = (1.0, 0.8, 0.5, 0.38)


@dataclass
class Section:
    start: int  # bar
    end: int
    level: int  # 0 original only, 1 light, 2 groove, 3 full
    build: bool = False  # ends in a build-up
    kind: str = ""  # club form: intro, verse, lift, build, drop, end, dj; "" in the song's own form


def _db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-6) if x.size else -120.0


def _bar_db(x: np.ndarray, sr: int, bars: list[np.ndarray]) -> np.ndarray:
    return np.array([_db(x[:, int(b[0] * sr) : int(b[-1] * sr)]) for b in bars])


_STEADY: dict[str, dict] = {}


def warp_stems(stems: dict[str, np.ndarray], sr: int, a: Analysis, rate: float, semitones: float,
               say=lambda m: None) -> tuple[dict[str, np.ndarray], Analysis]:
    """Move every stem onto a constant-tempo grid at `rate` times the original speed."""
    n = next(iter(stems.values())).shape[1]
    length = n / sr
    inside = (a.beats >= 0) & (a.beats < length - 0.05)
    beats = a.beats[inside]
    period = 60.0 / a.bpm / rate
    grid = beats[0] / rate + np.arange(len(beats)) * period
    say(f"moving the whole song onto a steady {60 / period:.1f} BPM grid")
    src, dst = wp.time_map(beats, grid, length)
    grid, dst = grid - dst[0], dst - dst[0]  # the output starts at time 0
    size = int(round(dst[-1] * sr))
    key = hashlib.sha1(f"{sr} {semitones}".encode() + src.tobytes() + dst.tobytes())
    for k, v in stems.items():
        key.update(k.encode() + np.ascontiguousarray(v).tobytes())
    if key.hexdigest() not in _STEADY:
        _STEADY.clear()  # one song at one speed: a changed setting is nearly always tried on the last remix
        _STEADY[key.hexdigest()] = {k: _pack(fit_length(wp.warp(v, sr, src, dst, semitones, k == "vocals", k == "vocals"), size))
                                    for k, v in stems.items()}
    out = {k: _unpack(*v) for k, v in _STEADY[key.hexdigest()].items()}
    first = int(np.argmax(inside))
    steady = Analysis(bpm=60 / period, beats=grid[0] + np.arange(-first, len(grid) + 8) * period, downbeat=a.downbeat,
                      key_root=a.key_root, mode=a.mode, chords=list(a.chords), duration=size / sr, meter=a.meter, pair=a.pair)
    if "drums" in out:
        steady.beats += beat_offset(out["drums"], sr, steady.beats)  # stretching a song by a quarter hands it back 10 ms late, and new drums would come early
    return out, retime(steady, 1.0, int(round(semitones)))


# ---------------------------------------------------------------- structure

def plan_sections(stems: dict[str, np.ndarray], sr: int, a: Analysis, electronic: bool) -> tuple[list[Section], int, int]:
    """Find phrases and how full each should be. Returns (sections, first sung bar, bars with music)."""
    bars = a.bars()
    total = _bar_db(sum(stems.values()), sr, bars)
    feats = np.stack([np.maximum(_bar_db(v, sr, bars), -50) for v in stems.values()], axis=1)
    top = np.percentile(total, 90)
    alive = np.where(total > top - 22)[0]
    n = int(alive[-1]) + 1 if len(alive) else len(bars)

    # phrase phase: where 8-bar lines coincide with real changes in the music
    def novelty(w):
        v = np.zeros(n + 1)
        for i in range(2, n - 1):
            v[i] = np.abs(feats[i : i + w].mean(axis=0) - feats[max(0, i - w) : i].mean(axis=0)).sum()
        return v

    change = novelty(1) + novelty(2) + novelty(4)
    prior = np.array([1.2, 1, 1.05, 1, 1.15, 1, 1.05, 0.95])  # songs mostly start on the phrase; fills come just before it
    phase = int(np.argmax([change[p:n:PHRASE].mean() * prior[p] for p in range(PHRASE)])) if n > 2 * PHRASE else 0
    cuts = sorted({0, n, *range(phase, n, PHRASE)})
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < 3:
        cuts.pop(-2)
    if len(cuts) > 2 and cuts[1] < 3:
        cuts.pop(1)

    vocal = _bar_db(stems["vocals"], sr, bars)[:n]
    sung = vocal > max(np.percentile(vocal, 85) - 10, -45)
    first_sung = next((i for i in range(n) if sung[i] and sung[i : i + 4].sum() >= 3), 0)

    spans = list(zip(cuts[:-1], cuts[1:]))
    drums = np.maximum(feats[:, list(stems).index("drums")], top - 30) if "drums" in stems else total
    score = np.array([total[s:e].mean() + 0.35 * drums[s:e].mean() for s, e in spans])
    hi = np.percentile(score, 95)
    full = score >= max(hi - 5.0, np.median(score) - 0.01)
    mid = score >= hi - 9.0
    levels = [3 if f else 2 if m else 1 for f, m in zip(full, mid)]
    for i, (s, e) in enumerate(spans):
        if e <= first_sung or (i == 0 and score[i] < hi - 3):
            levels[i] = min(levels[i], 0 if not full[i] else 1)
    if electronic:
        for i in range(1, len(levels) - 1):  # verse 1 light, verse 2 moving, then the drop
            if levels[i] == 1 and levels[i - 1] == 1 and levels[i + 1] == 3:
                levels[i] = 2
        run = 0
        for i, lv in enumerate(levels):  # never more than 32 bars flat out without a breather
            run = run + spans[i][1] - spans[i][0] if lv == 3 else 0
            if run > 32:
                levels[i], run = 2, 0
    if not any(lv == 3 for lv in levels):
        levels[int(np.argmax(score))] = 3
    out = [Section(s, e, lv) for (s, e), lv in zip(spans, levels)]
    for x, nxt in zip(out, out[1:]):
        x.build = nxt.level == 3 and x.level < 3 and x.end - x.start >= 4
    return out, first_sung, n


def find_choruses(stems: dict[str, np.ndarray], sr: int, a: Analysis, n_bars: int, first_sung: int,
                  sections: list[Section], hook: np.ndarray | None = None,
                  told: list[int] = ()) -> list[tuple[int, int]]:
    """Two places where the song sings its chorus, as (first bar, end), eight bars or more each.

    Loudness alone calls a full band's first verse a chorus. What makes a chorus is that the same words
    and tune come back, usually louder and higher than what is around them, and not straight away.
    hook: how much of the song's hook every bar sings (words.hook), when the words are known.
    told: bars where the user says a chorus starts. Two settle it; for one, its best match is looked for.
    """
    import librosa

    bars = a.bars()[:n_bars]
    n = len(bars)
    if n < 3 * PHRASE:
        return []
    low = 11025
    voice = librosa.resample(stems["vocals"].mean(axis=0), orig_sr=sr, target_sr=low)
    band = librosa.resample((stems["other"] + stems["bass"]).mean(axis=0), orig_sr=sr, target_sr=low)
    hop = 256
    words = librosa.feature.mfcc(y=voice, sr=low, n_mfcc=14, hop_length=hop)[1:]
    tune = librosa.feature.chroma_stft(y=voice, sr=low, hop_length=hop, n_fft=2048)
    chords = librosa.feature.chroma_stft(y=band, sr=low, hop_length=hop, n_fft=4096)
    height = librosa.feature.spectral_centroid(y=voice, sr=low, hop_length=hop)[0]
    steps = 16

    def per_bar(x):  # sixteen looks at every bar, so that words and notes have to come at the same moment
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
        out = np.zeros((n, x.shape[0] * steps))
        for i, b in enumerate(bars):
            at = np.linspace(b[0], b[-1], steps + 1) * low / hop
            for k in range(steps):
                j = min(int(at[k]), x.shape[1] - 1)
                out[i, k * x.shape[0] : (k + 1) * x.shape[0]] = x[:, j : max(j + 1, int(at[k + 1]))].mean(axis=1)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    alike = sum(w * (f @ f.T) for w, f in ((0.45, per_bar(words)), (0.35, per_bar(tune)), (0.2, per_bar(chords))))
    loud = _bar_db(sum(stems.values()), sr, bars)
    sung = _bar_db(stems["vocals"], sr, bars)
    there = sung > np.percentile(sung, 85) - 10
    high = np.array([np.mean(height[int(b[0] * low / hop) : int(b[-1] * low / hop) + 1]) for b in bars])
    z = lambda x: np.clip((x - np.median(x)) / (np.std(x) + 1e-6), -2, 2)  # noqa: E731
    power = 0.6 * z(loud) + 0.5 * z(sung) + 0.3 * z(np.where(there, high, np.median(high)))
    phase = sections[1].start % 4 if len(sections) > 1 else 0
    told = sorted({min(max(0, b), n - PHRASE) for b in told})
    told = [b for i, b in enumerate(told) if not i or b - told[i - 1] >= PHRASE][:2]
    starts = [b for b in range(n - PHRASE + 1) if there[b : b + PHRASE].mean() >= 0.6 or b in told]
    block = lambda p, q: float(np.mean([alike[p + k, q + k] for k in range(PHRASE)]))  # noqa: E731
    same = {(p, q): block(p, q) for p in starts for q in starts if q - p >= (3 if n >= 8 * PHRASE else 2) * PHRASE}
    if len(told) == 2:
        same[tuple(told)] = block(*told)
    if not same:
        return [(told[0], told[0] + PHRASE)] if told else []
    usual, spread = np.median(list(same.values())), np.std(list(same.values())) + 1e-6
    strong = {b: float(power[b : b + PHRASE].mean()) for b in starts}

    h = np.zeros(n) if hook is None else np.resize(np.asarray(hook, dtype=float), n)
    hooky = lambda b: float(h[b : b + PHRASE].mean())  # noqa: E731
    begins = lambda b: float(h[b : b + 2].mean() - (h[max(0, b - 4) : b].mean() if b else 0.0))  # noqa: E731

    def worth(p, q):
        early = max(0, first_sung + PHRASE - p) / PHRASE  # a verse comes first
        late = max(0.0, p / n - 0.45)
        return 0.5 * (same[p, q] - usual) / spread + 0.9 * (strong[p] + strong[q]) + 2.0 * (hooky(p) + hooky(q)) - 1.5 * early - 6.0 * late \
            + (0.4 if (p - phase) % 4 == 0 else 0.0) + (0.2 if (q - p) % 4 == 0 else 0.0)

    if len(told) == 1:
        pairs = [x for x in same if told[0] in x]
        if not pairs:
            return [(told[0], told[0] + PHRASE)]
        p, q = max(pairs, key=lambda x: (same[x] - usual) / spread + 0.9 * (strong[x[0]] + strong[x[1]]) + 2.0 * (hooky(x[0]) + hooky(x[1])))
    else:
        p, q = told or max(same, key=lambda x: worth(*x))
    lean = lambda b, k: float(np.mean(power[max(0, b) : b + k])) if b + k > 0 else -2.0  # noqa: E731

    first_beats = np.array([_db(stems["vocals"][:, int(b[0] * sr) : int((b[0] + 0.7 * (b[-1] - b[0])) * sr)]) for b in bars])
    held = first_beats > np.percentile(sung, 85) - 10
    told_lines = sung_lines(stems["vocals"], sr)
    again = same.get((p + PHRASE, q + PHRASE), usual) > usual + 0.4 * (same[p, q] - usual)
    size = 2 * PHRASE if again else PHRASE

    def sings_on(b, e, strict=False):  # a chorus is over when its last line is: no drop between "you're up" and "you're down"
        if e >= n:
            return 0.0
        bar = bars[e][-1] - bars[e][0]
        cut = any(x < bars[e][0] - 0.4 * bar and y > bars[e][0] + 0.3 * bar for x, y in told_lines)  # still in the middle of saying it
        return (1.2 * cut + 0.4 * float(held[e]) if strict else float(held[e])) + (0.0 if held[e - 1] else 0.6)  # nor bars after it with nobody singing

    def softens(e):  # the song itself steps back once the chorus has been said
        return float(np.clip(lean(e - 2, 2) - lean(e, 2), -1.5, 1.5)) if 2 <= e <= n - 2 else 0.0

    def edge(d):  # the chorus begins where the repeat begins and the energy steps up
        a0, b0 = p + d, q + d
        if (a0, b0) not in same or a0 < first_sung + 4:
            return -99.0
        before = float(np.mean([alike[a0 - k, b0 - k] for k in range(1, 5) if a0 >= k] or [usual]))
        step = np.mean([lean(b, 4) - lean(b - 4, 4) for b in (a0, b0)])
        return (same[a0, b0] - usual) / spread - 0.5 * (before - usual) / spread + 1.0 * step + 0.3 * strong[a0] + 0.3 * strong[b0] \
            + 1.5 * (begins(a0) + begins(b0)) - 0.8 * (sings_on(a0, a0 + size) + sings_on(b0, b0 + size)) \
            + 0.7 * (softens(a0 + size) + softens(b0 + size)) \
            + (0.4 if (a0 - phase) % 4 == 0 else 0.0) - 0.05 * abs(d)

    shift = 0 if told else max(range(-8, 6), key=edge)
    if edge(shift) > -99:
        p, q = p + shift, q + shift
    out = []
    for b, limit in ((p, q), (q, n)):  # does it go on for another eight bars at the same strength?
        c = b + PHRASE
        again = same.get((p + PHRASE, q + PHRASE), usual) > usual + 0.4 * (same[p, q] - usual)
        more = c + PHRASE <= limit and c in strong and strong[c] - strong[b] > (-0.6 if again else -0.1)
        e = b + (2 if more else 1) * PHRASE
        if h.any():  # as long as it goes on singing the hook, it is still the chorus: twelve bars are not eight
            usual_h = float(h[b:e].mean())
            while e - b < 2 * PHRASE and e + 4 <= limit and usual_h > 0 and h[e : e + 4].mean() >= 0.6 * usual_h and (h[e : e + 4] > 0).sum() >= 3:
                e += 4
        out.append((b, e))
    if told:
        return out

    def ends_badly(d):  # now that the lengths are known: does she get to finish, and to begin?
        if any(b + d < 0 or e + d > n or (b + d, e + d) == (0, n) for b, e in out):
            return 99.0
        late = [any(x < bars[b + d][0] - 0.6 * (bars[b + d][-1] - bars[b + d][0]) and y > bars[b + d][0] + 0.3 * (bars[b + d][-1] - bars[b + d][0]) for x, y in told_lines) for b, _ in out]
        return sum(sings_on(b + d, e + d, True) - 0.5 * softens(e + d) for b, e in out) + 0.8 * sum(late) + (1.5 if d else 0.0)

    d = min((0, -1, 1), key=ends_badly)
    return [(b + d, e + d) for b, e in out]


def find_chants(vocals: np.ndarray, sr: int, bars: list[np.ndarray], heard: list[tuple[float, float, str]],
                music: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Where a voice without words goes round and round ("ehh, ahh, ehh"), eight bars or more: a song's own drop.

    Three things together: a voice is there, hardly any words are, and it sounds like it did four bars ago.
    music: everything but the voice. The same chant over a breakdown is no drop. Without words to go by (heard is empty) nothing is claimed."""
    import librosa

    n = len(bars)
    if len(heard) < 20 or n < 2 * PHRASE:
        return []
    low, hop = 22050, 256
    y = librosa.resample(vocals.mean(axis=0), orig_sr=sr, target_sr=low)
    mel = np.log(librosa.feature.melspectrogram(y=y, sr=low, n_mels=40, hop_length=hop)[::2] + 1e-4)
    at = np.array([[np.interp(k / 4, np.arange(5), b[:5]) for k in range(16)] for b in bars]) * low / hop
    look = np.stack([np.interp(at.ravel(), np.arange(mel.shape[1]), m).reshape(n, 16) for m in mel], axis=1)
    look = look - look.mean(axis=2, keepdims=True)  # what moves inside the bar, not its colour
    flat = look.reshape(n, -1)
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-9)
    back = np.array([float(flat[b] @ flat[b - 4]) if b >= 4 else 0.0 for b in range(n)])
    again = np.maximum(back, np.append(back[4:], np.zeros(4)))
    level = _bar_db(vocals, sr, bars)
    there = level > np.percentile(level, 95) - 20
    said = np.array([sum(b[0] <= p < b[-1] for p, _, _ in heard) for b in bars])
    mark = np.zeros(n, dtype=bool)
    for b in range(n - PHRASE + 1):  # the transcriber makes up a word now and then, so the typical bar decides
        i = slice(b, b + PHRASE)
        if np.median(said[i]) < 1 and there[i].mean() >= 0.7 and again[i].mean() >= 0.55 and said[b] <= 2 and there[b]:
            mark[i] = True
    out, b = [], 0
    while b < n:
        e = b
        while e < n and mark[e]:
            e += 1
        stop = e
        while stop > b and said[stop - 1] > 2:  # the last eight bars may reach into the next line
            stop -= 1
        if stop - b >= PHRASE:
            out.append((b, stop))
        b = max(e, b + 1)
    full = _bar_db(music, sr, bars) if music is not None else level
    strong = [float(np.median(full[p:q])) for p, q in out]
    return [r for r, x in zip(out, strong) if x >= max(strong) - 6]


def mark_choruses(sections: list[Section], choruses: list[tuple[int, int]]) -> list[Section]:
    """The same sections, with exactly these choruses as the full ones."""
    level = [min(2, s.level) for s in sections for _ in range(s.start, s.end)]
    first = sections[0].start
    marks = {s.start for s in sections} | {b for c in choruses for b in c if b < sections[-1].end}
    for lo, hi in choruses:
        level[lo - first : hi - first] = [3] * (min(hi, sections[-1].end) - lo)
    edges = sorted(marks) + [sections[-1].end]
    out = [Section(p, q, level[p - first]) for p, q in zip(edges, edges[1:])]
    for x, nxt in zip(out, out[1:]):
        x.build = nxt.level == 3 and x.level < 3 and x.end - x.start >= 4
    return out


def describe(sections: list[Section], a: Analysis) -> str:
    names = {0: "original", 1: "light", 2: "groove", 3: "full"}
    bars = a.bars()
    parts = []
    for s in sections:
        if parts and parts[-1][1] == names[s.level]:
            continue
        t = bars[s.start][0]
        parts.append((f"{int(t // 60)}:{int(t % 60):02d}", names[s.level]))
    return ", ".join(f"{t} {n}" for t, n in parts)


# ---------------------------------------------------------------- new parts

def _rotate(pattern: str, bars: int) -> str:
    """Multi-bar loops start on the phrase line, not on bar 0."""
    k = (bars * 16) % len(pattern)
    return pattern[-k:] + pattern[:-k] if k else pattern


def arrange_tropical(layers: list[Layer], sections: list[Section]) -> list[Layer]:
    """Tropical house, after how Kygo's songs are put together: piano and strings carry the song, the
    chords and bass bounce together off the beat (and only in the drop), percussion arrives piece by
    piece, the second verse keeps a light beat, and nothing bangs."""
    def bars(*kinds):
        return [b for s in sections if s.kind in kinds for b in range(s.start, s.end)]

    def part(sound, pattern, where, gain, name, notes="C", octave=3, length=1.0, pan=0.0):
        return Layer(sound, pattern, notes=notes, octave=octave, gain_db=gain, length=length, pan=pan,
                     bars=sorted(where), follow_energy=False, name=name)

    drops = [s for s in sections if s.kind == "drop"]
    verses = [s for s in sections if s.kind == "verse"]
    builds = [s for s in sections if s.kind == "build"]
    dj = [b for s in sections if s.kind == "dj" for b in range(s.start, s.end)]
    dj2 = [b for s in sections if s.kind == "dj" and s.level >= 2 for b in range(s.start, s.end)]
    first, later = verses[:1], verses[1:]
    half = lambda s: (s.start + s.end) // 2  # noqa: E731
    open_v = [b for s in first for b in range(s.start, half(s))]  # voice and slow piano, nothing else
    warm_v = [b for s in first for b in range(half(s), s.end)]
    beat_v = [b for s in later for b in range(s.start, s.end)]
    lift, drop = bars("lift"), bars("drop")
    build = [b for s in builds for b in range(s.start, s.end - 1)]
    run = [b for s in builds for b in range(max(s.start, s.end - 4), s.end - 1)]  # the last bars before the breath
    full = [b for s in drops for b in range(s.start + min(4, (s.end - s.start) // 2), s.end)]  # snaps come in halfway
    late = [b for s in drops[1:] for b in range(half(s), s.end)]
    out = []
    for l in layers:  # the genre's own kit and chords: the drop
        play = full if l.sound in ("snap", "clap") else drop
        if role(l.sound) == "drums":
            play = play + (dj2 if l.sound in KICKS else dj)
        elif role(l.sound) == "bass":
            play = play + dj2
        out.append(replace(l, bars=sorted(play), follow_energy=False))
    out += [
        part("warmpiano", "X.......x.......", open_v + bars("intro", "end"), -5, "slow piano", length=8),
        part("warmpiano", "x.......x.......", open_v + warm_v + beat_v + lift + bars("intro", "end") + build, -8, "left hand", notes="R", octave=2, length=8),
        part("warmpiano", "X..x..x...x.x...", warm_v + beat_v + lift + build + dj, -6, "piano", length=3),
        part("warmpiano", "x...x..x..x..x..", drop, -12, "left hand bounce", notes="R5", octave=2, length=1.6),
        part("strings", "X...............", warm_v + lift + build + bars("end"), -14, "held strings", length=16.5),
        part("strings", "X...............", [s.end - 1 for s in builds], -10, "strings into the drop", octave=4, length=16.5),  # a slow bar of silence is a hole
        part("warmpiano", "X.......X...X...", [s.end - 1 for s in builds], -6, "piano into the drop", octave=4, length=8),
        part("strings", "X...............", lift + build, -19, "high strings", notes="5", octave=4, length=16.5),
        part("guitar", "x.x.x.x.x.x.x.x.", beat_v + lift, -15, "picked guitar", notes="A", octave=3, length=3, pan=0.35),
        part("marimba", "..x..x..x..x..x.", late, -15, "marimba", notes="A", octave=4, length=2, pan=-0.35),
        part("pad", "X...............", bars("intro", "verse", "lift", "end", "dj") + drop, -22, "air pad", length=16.5),
        part("sub", "X.........x.....", lift[: len(lift) // 2] + beat_v, -9, "soft bass", notes="R", octave=1, length=6),
        # percussion, a piece at a time
        part("kick", "X.....x.X.......", warm_v[len(warm_v) // 2 :] + lift[len(lift) // 4 :], -12, "soft kick"),
        part("kick", "X...X...X...X...", beat_v[2:], -9, "light kick"),
        part("snap", "x...x...x...x...", run, -12, "build snaps"),  # no low end at all: its return is the drop
        part("tambourine", "..x...x...x...x.", beat_v[4:] + build, -16, "light tambourine", pan=0.2),
        part("hat", "x...x...x...x...", beat_v + build, -18, "light hat"),
        part("shaker", "x.-.x.-.x.-.x.-.", beat_v[len(beat_v) // 2 :] + lift, -17, "light shaker", pan=-0.3),
        part("snap", "....x.......x...", lift + beat_v[len(beat_v) // 2 :], -11, "light snaps"),
        part("crash", "X...............", [s.start for s in drops] + [s.end for s in drops if s is not drops[-1]], -20, "soft crash"),
        part("riser", "x...............", [s.start - 1 for s in sections if s.kind in ("lift", "drop") and s.start > 0], -18, "swell", length=16),
    ]
    return out


@dataclass(frozen=True)
class Drop:
    """What makes one dance style's drop its own: who hits the chords, on which rhythm, who plays the
    tune and how short the notes are. The song's own instrument only colours it (see dress)."""
    body: tuple[str, int, float]  # the chords everybody hears: sound, octave, length in 16ths
    rhythms: tuple[str, ...]  # what the chords play; the one closest to how the chorus is sung wins
    lead: list  # sound, octaves up, gain: who plays the tune
    more: list  # who joins for the second eight bars
    riff: str = ""  # the tune's own rhythm, when it is not the chords'
    says: str = "xxxx"  # in which bars of every four the tune speaks before she sings; the gaps are the point
    gate: float = 0.85  # how much of each note sounds: short is tight, long is lush
    wide: str = ""  # a long chord behind the later bars, for styles that float; without it the gaps stay gaps
    loud: tuple[float, float, float, float] = (3.0, -1.0, -0.5, 1.0)  # drums, bass, chords, tune: dB against the voice
    loops: tuple[str, ...] = ()  # chords the style likes, a bar each, as degrees of the minor scale; none: the song's own
    rich: bool = False  # chords with their seventh
    last: tuple[str, str, str, int] = ("pluck", "xxxxxxxxxxxxxxxx", "A", 5)  # what only the last drop has: sound, pattern, notes, octave


@dataclass(frozen=True)
class Flow:
    """A style's running order: how many bars the riff has to itself, how long the drops are, and what leads in."""
    riff: int = 8  # instrumental bars before the chorus is sung over the beat
    first: int = 16
    last: int = 24
    build: int = 8
    groove: bool = False  # club styles that never quite stop: the beat runs under the verse and the lift


OFFBEATS = "..x..x.x..x..x.x"  # stabs that leave the kick's beats empty
SAWS = Drop(("supersaw", 3, 2.2), ("X..X..X...X..X..",), [("supersaw", 0, 1.0), ("pluck", 0, 0.7)], [("supersaw", -12, 0.6)])
_ANTHEMS = [("anthem", 0, 1.0), ("anthem", -12, 0.25), ("anthem", 12, 0.3), ("pluck", 0, 0.5)]
DROPS = {
    "edm": Drop(("supersaw", 3, 1.8), RHYTHMS, _ANTHEMS, [("anthem", 12, 0.35)], gate=0.7, loud=(3.0, -1.0, 1.0, 2.5)),
    "progressive_house": Drop(("piano", 3, 2.6), ("X.....X...X..X..", "X..X....X..X..X.", "X.....X.X.....X."),
                              [("piano", 0, 1.0), ("piano", 12, 0.6), ("softlead", 0, 0.5)], [("anthem", 0, 0.6), ("brass", 0, 0.4)], riff="X.X.X..X..X.X.X.", gate=1.0, loud=(2.5, -1.0, 1.0, 2.5), last=("strings", "X...............", "C", 4)),
    "country_edm": Drop(("strum", 3, 1.8), ("X..X..X.X..X..X.", "X.X..X..X.X..X.."),
                        [("banjo", 0, 1.0), ("fiddle", 0, 0.9), ("guitar", -12, 0.5)], [("fiddle", 12, 0.5), ("anthem", 0, 0.5)], gate=0.7, loud=(3.0, -1.0, 0.5, 2.5), last=("banjo", "x.xxx.xxx.xxx.xx", "A", 4)),
    "house": Drop(("piano", 4, 1.5), ("X..X..X...X.X...", "X..X...X..X..X..", "X.X..X....X..X.."),
                  [("pluck", 0, 1.0), ("supersaw", 0, 0.35)], [("piano", 12, 0.3)], riff="..X..X..X..X....", says=".x.x", gate=0.6, loud=(3.0, -0.5, 3.5, 0.5),
                      loops=("1 1 6 7", "6 7 1 1"), rich=True, last=("strings", "X...............", "5", 5)),
    "tech_house": Drop(("organ", 3, 0.9), ("..X.......X..X..", "...X..X.....X..."), [("pluck", 0, 1.0), ("lead", -12, 0.4)], [("lead", 0, 0.3)],
                       riff="X..X..X.........", says="...x", gate=0.5, loud=(3.0, 1.0, 1.5, 1.0),
                      loops=("1 1 1 1 7 7 1 1", "1 1 1 1 6 6 1 1", "1 1 1 1 4 4 1 1"), last=("marimba", "x..x..x...x..x..", "A", 5)),
    "techno": Drop(("power", 2, 0.8), ("X..X..X.........", "..X..X..X..X...."), [("lead", 0, 1.0), ("supersaw", -12, 0.3)], [("lead", 12, 0.3)],
                   riff="X..X..X..X..X...", says="..xx", gate=0.4, loud=(3.5, 0.0, 1.0, 1.5),
                      loops=("1 1 1 1 1 1 1 1", "6 6 6 6 1 1 1 1", "4 4 4 4 1 1 1 1"), last=("bell", "..x..x..x..x..x.", "R5", 5)),
    "trance": Drop(("supersaw", 3, 1.2), ("..X...X...X...X.",), [("pluck", 0, 1.0), ("bell", 0, 0.5), ("supersaw", 0, 0.45)], [("supersaw", 0, 0.5), ("pluck", 12, 0.5)],
                   riff="X.XXX.XXX.XXX.X.", gate=0.7, wide="strings", loud=(2.5, -0.5, 0.0, 2.0),
                      loops=("1 1 6 6 3 3 7 7", "1 1 7 7 6 6 7 7", "1 1 3 3 6 6 7 7"), last=("supersaw", "x.xxx.xxx.xxx.xx", "A", 5)),
    "hardstyle": Drop(("supersaw", 3, 3.0), ("X.....X.....X...", "X...X.....X.X..."), [("lead", 0, 1.0), ("lead", 12, 0.5), ("anthem", 0, 0.3)], [("choir", 0, 0.6), ("anthem", 0, 0.3)],
                      riff="X...X.X.X...X.X.", gate=0.95, loud=(4.0, -1.0, -2.0, 2.0),
                      loops=("1 6 3 7", "1 7 6 7", "6 7 1 1"), last=("strings", "x.x.x.x.x.x.x.x.", "C", 4)),
    "dubstep": Drop(("supersaw", 3, 2.5), ("X.............X.", "X.....X........."), [("lead", 0, 1.0), ("chip", 0, 0.3)], [("supersaw", 0, 0.5)],
                    riff="........X.X.X...", says=".x.x", gate=0.7, loud=(3.0, 2.5, 0.5, 1.5),
                      loops=("6 6 7 7 1 1 1 1", "1 1 6 6 3 3 7 7", "1 1 7 7 6 6 7 7"), last=("choir", "X...............", "C", 4)),
    "dnb": Drop(("piano", 4, 1.8), ("X.....X.........", "X..X......X....."), [("softlead", 0, 1.0), ("pluck", 0, 0.6)], [("strings", 0, 0.8)],
                riff="X.....X...X.....", gate=0.7, wide="strings", loud=(3.0, 0.5, 0.0, 1.5),
                      loops=("1 1 6 6 3 3 7 7", "6 6 7 7 1 1 1 1", "1 1 6 6 4 4 7 7"), rich=True, last=("bell", "x..x..x...x..x..", "A", 5)),
    "future_bass": Drop(("supersaw", 4, 2.8), ("X..X..X.X..X..X.", "X.X...X.X...X.X."), [("bell", 0, 1.0), ("chip", 0, 0.35)], [("softlead", 0, 0.6)],
                        riff="..X.X.....X.X.X.", gate=0.8, loud=(2.0, 0.0, 2.0, -1.5),
                      loops=("6 7 5 1", "6 5 1 3", "1 6 7 5"), rich=True),
    "ukgarage": Drop(("organ", 3, 1.1), ("...X..X.....X...", "..X..X....X..X.."), [("softlead", 0, 1.0), ("pluck", 0, 0.7)], [("vibes", 12, 0.5)],
                     riff="X..X....X.X..X..", says="x.xx", gate=0.6, loud=(3.0, 0.5, 1.0, 2.0),
                      loops=("6 6 5 5", "6 5 1 1", "1 1 6 5"), rich=True, last=("vibes", "...x..x.....x.x.", "A", 5)),
    "jersey_club": Drop(("pluck", 4, 1.0), ("X..X..X.........", "X..X..X...X....."), [("bell", 0, 1.0), ("pluck", 0, 0.6)], [("softlead", 0, 0.6)],
                        riff="........X.X..X..", gate=0.5, loud=(3.5, 1.0, 0.5, 0.5),
                      loops=("6 5 1 1", "1 1 6 7"), rich=True, last=("bell", "x.....x.....x...", "A", 5)),
    "synthwave": Drop(("supersaw", 3, 5.0), ("X.......X.....X.", "X.....X.X......."), [("lead", 0, 1.0), ("softlead", -12, 0.5)], [("supersaw", 0, 0.5)],
                      riff="X...X.X...X.X...", gate=1.0, wide="strings", loud=(2.0, 0.0, -1.0, 1.0),
                      loops=("6 6 7 7 1 1 1 1", "1 1 6 6 3 3 7 7")),
    "chiptune": Drop(("chip", 3, 1.0), ("X..X..X..X..X.X.",), [("chip", 0, 1.0)], [("chip", 12, 0.5)], riff="X.X.XX..X.X.XX..", gate=0.6, last=("chip", "xxxxxxxxxxxxxxxx", "A", 5)),
}


@dataclass(frozen=True)
class Scene:
    """What happens around the voice before the drop. Parts are (sound, pattern, notes, octave, gain, length)."""
    verse: tuple  # the first part plays from the start (and in the intro and ending), the rest from halfway
    lift: tuple
    build: tuple
    band: float = 0.7  # how much of the song's own band stays under the verse


HOLD, QUARTERS, STEADY, RUN = "X...............", "x...x...x...x...", "x.x.x.x.x.x.x.x.", "xxxxxxxxxxxxxxxx"
_CLAPS = ("clap", QUARTERS, "R", 2, -4, 1)
SCENES = {
    "edm": Scene((("piano", "X.......x.......", "C", 3, -11, 8), ("strings", HOLD, "C", 3, -16, 16.5)),
                 (("piano", "X..X..X...X.X...", "C", 3, -11, 3), ("strings", HOLD, "C", 4, -15, 16.5), _CLAPS),
                 (("supersaw", STEADY, "C", 4, -9, 1.6), ("piano", "X..X..X...X.X...", "C", 3, -12, 3), _CLAPS), band=0.55),
    "house": Scene((("organ", "..x...x...x...x.", "C", 3, -13, 1.6), ("conga", "..x....x..x.x...", "R", 2, -15, 1)),
                   (("piano", "X..X..X...X.X...", "C", 4, -12, 1.5), ("organ", HOLD, "C", 3, -17, 16), ("conga", "..x....x..x.x...", "R", 2, -14, 1)),
                   (("piano", STEADY, "C", 4, -11, 1.2), ("organ", HOLD, "C", 4, -15, 16), _CLAPS), band=0.4),
    "tech_house": Scene((("marimba", "x..x..x...x..x..", "R5", 4, -13, 1.5), ("shaker", RUN, "R", 2, -18, 1)),
                        (("marimba", "x..x..x...x..x..", "R5", 4, -12, 1.5), ("lead", "..x.......x..x..", "R", 3, -15, 1), ("conga", "..x....x..x.x...", "R", 2, -12, 1)),
                        (("marimba", RUN, "R5", 4, -13, 1), ("lead", STEADY, "R", 3, -14, 1), _CLAPS), band=0.3),
    "techno": Scene((("pad", HOLD, "R5", 2, -11, 16.5), ("lead", "x.xx.xx.x.xx.xx.", "R", 3, -18, 0.8)),
                    (("pad", HOLD, "R5", 2, -12, 16.5), ("lead", "x.xx.xx.x.xx.xx.", "R", 3, -14, 0.8), ("rim", "...x..x....x..x.", "R", 2, -13, 1)),
                    (("lead", RUN, "R", 4, -14, 0.8), ("pad", HOLD, "R5", 3, -12, 16.5), _CLAPS), band=0.2),
    "trance": Scene((("strings", HOLD, "C", 3, -13, 16.5), ("bell", QUARTERS, "A", 5, -19, 4)),
                    (("strings", HOLD, "C", 4, -14, 16.5), ("pluck", RUN, "A", 4, -13, 1.2)),
                    (("supersaw", RUN, "A", 4, -10, 0.9), ("strings", HOLD, "C", 4, -13, 16.5)), band=0.3),
    "hardstyle": Scene((("choir", HOLD, "C", 3, -13, 16.5), ("piano", "X.......X.......", "R5", 3, -12, 8)),
                       (("choir", HOLD, "C", 4, -14, 16.5), ("strings", STEADY, "C", 3, -13, 1.4), _CLAPS),
                       (("supersaw", "X...X...X...X...", "C", 3, -9, 3), ("choir", HOLD, "C", 4, -13, 16.5), _CLAPS), band=0.35),
    "dubstep": Scene((("pad", HOLD, "C", 3, -13, 16.5), ("bell", "x.....x...x.....", "A", 5, -18, 5)),
                     (("strings", HOLD, "C", 3, -14, 16.5), ("bell", "x.....x...x.....", "A", 5, -16, 5), ("snap", "........x.......", "R", 2, -7, 1)),
                     (("lead", STEADY, "R", 4, -13, 1.2), ("strings", HOLD, "C", 4, -13, 16.5), _CLAPS), band=0.4),
    "dnb": Scene((("piano", "x.....x.........", "C", 4, -13, 5), ("shaker", RUN, "R", 2, -19, 1)),
                 (("piano", "x.....x...x.....", "C", 4, -12, 4), ("strings", HOLD, "C", 4, -16, 16.5), ("hat", STEADY, "R", 2, -13, 1), ("rim", "....x.......x...", "R", 2, -10, 1)),
                 (("strings", STEADY, "C", 4, -12, 1.5), ("piano", "x..x..x...x..x..", "C", 4, -11, 2), ("snare", QUARTERS, "R", 2, -8, 1)), band=0.45),
    "future_bass": Scene((("pluck", "x..x..x...x..x..", "C", 4, -13, 2), ("snap", "........x.......", "R", 2, -9, 1)),
                         (("supersaw", "X.....x...x.....", "C", 3, -15, 5), ("bell", "x..x..x...x.x...", "A", 5, -17, 2), ("snap", "........x.......", "R", 2, -7, 1)),
                         (("supersaw", STEADY, "C", 4, -11, 1.8), ("bell", STEADY, "A", 5, -16, 1.5), _CLAPS), band=0.35),
    "ukgarage": Scene((("vibes", "...x..x.....x...", "C", 4, -14, 3), ("pad", HOLD, "C", 3, -17, 16.5)),
                      (("organ", "...x..x.....x...", "C", 4, -13, 1.2), ("vibes", "x.....x...x.....", "A", 5, -16, 3)),
                      (("organ", STEADY, "C", 4, -12, 1), ("pad", HOLD, "C", 4, -14, 16.5), _CLAPS), band=0.35),
    "jersey_club": Scene((("bell", "x.....x.....x...", "A", 4, -15, 3), ("pluck", "x..x..x.x.x..x..", "C", 3, -15, 1.5)),
                         (("pluck", "x..x..x.x.x..x..", "C", 4, -12, 1.5), ("bell", "x.....x.....x...", "A", 5, -16, 3)),
                         (("pluck", STEADY, "C", 4, -11, 1.2), ("bell", QUARTERS, "A", 5, -14, 2), _CLAPS), band=0.35),
    "synthwave": Scene((("pad", HOLD, "C", 3, -12, 16.5), ("lead", STEADY, "A", 3, -18, 1.5)),
                       (("pad", HOLD, "C", 4, -14, 16.5), ("lead", RUN, "A", 4, -16, 0.9), ("bass", STEADY, "R", 1, -13, 1.5)),
                       (("supersaw", "X...X...X...X...", "C", 4, -11, 3.5), ("lead", RUN, "A", 4, -14, 0.9), ("snare", QUARTERS, "R", 2, -9, 1)), band=0.3),
    "chiptune": Scene((("chip", QUARTERS, "A", 4, -15, 2),), (("chip", STEADY, "A", 4, -14, 1.2), ("chip", "x...x...x...x...", "R", 2, -14, 3)),
                      (("chip", RUN, "A", 5, -14, 0.9), ("snare", QUARTERS, "R", 2, -8, 1)), band=0.3),
}
FLOWS = {  # bars. Club styles roll on; festival ones stop, climb and hit
    "edm": Flow(riff=0, last=32),  # riff=0: everybody sings from the first beat of the drop (the user's pick of three)
    "progressive_house": Flow(riff=0),
    "country_edm": Flow(riff=0),
    "house": Flow(riff=0, build=4, groove=True),
    "tech_house": Flow(first=24, last=24, build=4, groove=True),  # beat, bass and stab alone first
    "techno": Flow(first=32, last=32, build=4, groove=True),
    "trance": Flow(riff=0, last=32),
    "hardstyle": Flow(riff=0),
    "dubstep": Flow(first=24, last=24),
    "dnb": Flow(riff=0, first=32, last=32),
    "future_bass": Flow(riff=0, build=4),
    "ukgarage": Flow(riff=0, build=4, groove=True),
    "jersey_club": Flow(riff=0, build=4, groove=True),
    "synthwave": Flow(riff=0),
}


COLOUR = -8.0  # dB: how far behind the style's own sounds the song's instrument plays


_DEGREES = {1: (0, "min"), 3: (3, "maj"), 4: (5, "min"), 5: (7, "min"), 6: (8, "maj"), 7: (10, "maj")}  # of the minor scale


def _with_seventh(c: Chord, home: int) -> Chord:
    """Its seventh, from the scale: only the chord on the seventh degree has a flat one over a major third."""
    return replace(c, seventh=10 if c.quality == "min" or (c.root - home) % 12 == 10 else 11, then=_with_seventh(c.then, home) if c.then else None)


def _rub(chords: list[Chord], tune: list[list]) -> float:
    """How badly a sung tune rubs against chords, 0 to 1: time spent a semitone from a chord note without being on one."""
    bad = total = 0.0
    for c, bar in zip(chords, tune):
        for at, length, note in bar:
            p, tones = round(note) % 12, c.at(at / 16).triad
            total += length
            if p not in tones:
                bad += length * (1.0 if (p + 1) % 12 in tones or (p - 1) % 12 in tones else 0.2)
    return bad / total if total else 0.0


def own_loop(chords: list[Chord]) -> list[Chord]:
    """The song's chords as a loop of four or eight bars. Dance music goes round: in 65 drops of two DJ sets 70% of bars
    have the chord of four bars before, and one chord heard wrongly would otherwise trip the riff. Only for the odd bar: a
    chorus whose second half has other chords is no loop, and got them under its first half too."""
    def vote(n):
        got = [Counter(c.name for c in chords[i::n]).most_common(1)[0] for i in range(min(n, len(chords)))]
        return [next(c for c in chords if c.name == name) for name, _ in got], sum(k for _, k in got) / len(chords)
    (four, a), (eight, b) = vote(4), vote(8)
    n, loop = (4, four) if a >= b - 0.15 else (8, eight)
    return [loop[i % n] for i in range(len(chords))] if max(a, b) >= 0.8 else list(chords)


def hold_loop(form: Form, chords: list[Chord], melody: dict[int, list], span: int = 4) -> tuple[list[int], dict[int, Chord]]:
    """One loop of the song under the whole drop: which of its bars the band plays at every bar, and the chords of those bars.

    A chorus often ends on other chords than it runs on. VAVO keeps We Got History's two-bar loop going under all sixteen bars while the
    singer carries on; we followed the song into the chorus's last, hanging chords and went round on those. Where the chorus is a loop
    already, or the loop rubs against what is sung, the song is left as it is."""
    under, found = list(form.order), {}
    drops = [range(s.start, s.end) for s in form.sections if s.kind == "drop"]
    of = lambda b: chords[min(form.order[b], len(chords) - 1)]  # noqa: E731
    if not drops or not chords or len(drops[0]) < PHRASE:
        return under, found
    opening = [of(b) for b in drops[0][:PHRASE]]
    fits = lambda x, y: 0.5 * sum(x.at(p).triad == y.at(p).triad for p in (0, 0.7))  # noqa: E731
    loop = None
    for n in (2, 4):
        votes = [max(opening[i::n], key=lambda c: (sum(fits(c, d) for d in opening[i::n]), c.then is not None)) for i in range(n)]  # noqa: B023
        if np.mean([fits(votes[i % n], c) for i, c in enumerate(opening)]) >= 0.8:
            loop = votes
            break
    if loop is None or len({c.name for c in loop}) < 2:
        return under, found
    for x in drops:
        own, held = [of(b) for b in x], [loop[i % len(loop)] for i in range(len(x))]
        tune = [melody.get(form.order[b], []) if form.sung[b] else [] for b in x]
        if np.mean([fits(a, b) for a, b in zip(own, held)]) > 0.85 or _rub(held, tune) > _rub(own, tune) + 0.08:
            continue
        for i, b in enumerate(x):
            under[b], found[b] = form.order[drops[0][i % span]], held[i]
    return under, found


def drop_chords(chords: list[Chord], tune: list[list], drop: Drop, key_root: int, mode: str) -> tuple[list[Chord], bool]:
    """The chords of one drop, and whether they are new. A remixer writes new chords under the voice where the style
    wants them, but the remixes measured beside their originals keep the song's own (VAVO both chords of every bar), and a listener heard
    ours as "not aligned with the song": so only where the song's own, as we heard them, rub clearly worse against what is sung. tune: the sung notes, bar by bar, as `find_hooks` gives them."""
    home = key_root if mode == "minor" else (key_root + 9) % 12
    scale = {((home + o) % 12, q) for o, q in _DEGREES.values()}
    best, new = own_loop(chords), False
    if drop.loops and np.mean([(c.root, c.quality) in scale for c in chords]) >= 0.7:  # else the key is a guess
        tries = []
        for loop in drop.loops:
            deg = [_DEGREES[int(d)] for d in loop.split()]
            tries.append([Chord((home + deg[i % len(deg)][0]) % 12, deg[i % len(deg)][1]) for i in range(len(chords))])
        rub = [_rub(t, tune) for t in tries]
        pick = int(np.argmin([x + 0.02 * i for i, x in enumerate(rub)]))
        if rub[pick] < _rub(best, tune) - 0.08:
            best, new = tries[pick], True
    return [_with_seventh(c, home) for c in best] if drop.rich else best, new


def drop_of(genre: str, form: str) -> Drop:
    """A style's own drop, or for one that was designed or blended, that of the family it belongs to."""
    return DROPS.get(genre) or DROPS.get({"anthem": "edm", "folk": "progressive_house"}.get(form, ""), SAWS)


def arrange_club(layers: list[Layer], sections: list[Section], groove: bool = False, scene: Scene = SCENES["edm"]) -> list[Layer]:
    """Who plays where in a dance remix. The genre's own parts are saved for the drop (and DJ
    intro/outro), so that it is the first time the whole thing is heard."""
    def bars(*kinds, last=None):
        return [b for s in sections if s.kind in kinds for b in range(s.start, s.end if last is None else s.end - last)]

    drops = [s for s in sections if s.kind == "drop"]
    builds = [s for s in sections if s.kind == "build"]
    dj = [s for s in sections if s.kind == "dj"]
    quiet = lambda **k: dict(follow_energy=False, **k)  # noqa: E731
    fills = {b for s in drops for b in range(s.start + 7, s.end, 8)}  # the kick steps out for a bar, then lands again
    out = []
    phase = drops[0].start % PHRASE if drops else 0
    grown = [b for s in drops for b in range(s.start + min(PHRASE, s.end - s.start), s.end)]  # what a drop has left to give when the chorus lands on it
    verses = [s for s in sections if s.kind == "verse"]
    late = [b for s in verses for b in range((s.start + s.end) // 2, s.end)]
    soon = [b for s in verses for b in range(s.start + min(4, (s.end - s.start) // 2), s.end)]  # something new every few bars
    rolling = sorted({*(late + bars("lift") if groove else []), *(b for s in verses if s.level == 2 for b in range(s.start, s.end))})
    for l in layers:
        if l.sound == "crash":
            continue
        r = role(l.sound)
        play = grown if l.sound in LIGHT_DRUMS and any(x.sound == "openhat" for x in layers) else bars("drop")
        if r == "drums":
            play = play + [b for s in dj if s.level >= 2 or l.sound not in KICKS for b in range(s.start, s.end)]
            if l.sound in KICKS:
                first = [s for s in dj if s.start == 0 or (s.level == 2 and s.start < drops[0].start)]
                ease = {b for s in first[-1:] for b in range(s.end - 4, s.end)}  # hand over to the verse gently
                play = [b for b in play if b not in fills and b not in ease]
        elif r == "bass":
            play += [b for s in dj if s.level >= 2 for b in range(s.start, s.end)]
        if l.sound in ("wobble", "reese") and len(drops) > 1:  # where the bass is the star, the last drop is not a copy of the first
            new = {b for b in range(drops[-1].start, drops[-1].end) if (b - drops[-1].start) % 2}
            out.append(replace(l, pattern="x.x.x...x...xx..", length=min(l.length, 1.8), bars=sorted(new), follow_energy=False, name="second drop bass"))
            play = [b for b in play if b not in new]
        out.append(replace(l, pattern=_rotate(l.pattern, phase), bars=sorted(play), follow_energy=False))
        if rolling and r in ("drums", "bass"):  # the same beat, further away
            out.append(replace(l, pattern=_rotate(l.pattern, phase), gain_db=l.gain_db - (10 if r == "drums" else 5 if groove else 3), bars=[b for b in rolling if b not in late or not groove] if r == "bass" else rolling, follow_energy=False, name="groove " + l.sound))
    build = bars("build", last=1)
    for where, parts in ((None, scene.verse), (bars("lift"), scene.lift), (build, scene.build)):
        for k, (sound, pattern, notes, octave, gain, length) in enumerate(parts):
            if where is None:
                on = soon if k else bars("intro", "verse", "end")
            else:
                on = where
            if role(sound) == "music":
                gain += 20 * float(np.log10(match_gain(sound, "piano")))  # as loud as a piano would be
            out.append(Layer(sound, pattern, notes=notes, octave=octave, gain_db=gain, length=length, bars=on,
                             name=f"{'verse' if where is None else 'build' if where is build else 'lift'} {sound}", **quiet()))
    out += [
        Layer("shaker", "x-x-x-x-x-x-x-x-", gain_db=-16, pan=0.2, bars=[] if groove else [b for b in late if b not in rolling] + bars("lift"), name="verse shaker", **quiet()),
        Layer("crash", "X...............", gain_db=-14, bars=[b for s in drops for b in range(s.start, s.end, 8)] + [s.start for s in sections if s.kind == "lift"], name="crash", **quiet()),
        Layer("snareroll", "............x.xX", gain_db=-10, bars=sorted(fills), name="fill", **quiet()),
        Layer("impact", "X...............", gain_db=-10, bars=[s.start for s in drops], name="impact", **quiet()),
        Layer("riser", "x...............", length=16, gain_db=-22, bars=[s.start - 1 for s in sections if s.kind in ("verse", "lift") and s.start > 0], name="air", **quiet()),
    ]
    return [l for l in out + _rolls(builds) if l.bars]  # rolls: twice as fast every time, then nothing for the last bar


def arrange_folk(layers: list[Layer], sections: list[Section], country: bool = False) -> list[Layer]:
    """Folk-flavoured progressive house, after published recreations of Avicii's songs: guitar alone,
    guitar and voice, a chorus with piano and drums, a build that strips the drums away, then a drop
    where piano and saws play the same chords (lowest note doubled an octave down) over the guitar.
    country: banjo and fiddle where Avicii has a piano."""
    def bars(*kinds):
        return [b for s in sections if s.kind in kinds for b in range(s.start, s.end)]

    def part(sound, pattern, where, gain, name, notes="C", octave=3, length=1.0, pan=0.0):
        return Layer(sound, pattern, notes=notes, octave=octave, gain_db=gain, length=length, pan=pan,
                     bars=sorted(where), follow_energy=False, name=name)

    drops = [s for s in sections if s.kind == "drop"]
    builds = [s for s in sections if s.kind == "build"]
    verse, lift, drop = bars("verse"), bars("lift"), bars("drop")
    late = [b for s in sections if s.kind == "verse" for b in range((s.start + s.end) // 2, s.end)]
    build = [b for s in builds for b in range(s.start, s.end - 1)]  # the last bar is a held breath
    dj, dj2 = bars("dj"), [b for s in sections if s.kind == "dj" and s.level >= 2 for b in range(s.start, s.end)]
    fills = {b for s in drops for b in range(s.start + 7, s.end, 8)}
    out = []
    for l in layers:
        play = list(drop)
        if role(l.sound) == "drums":
            play += dj2 if l.sound in KICKS else dj
            if l.sound in KICKS:
                play = [b for b in play if b not in fills]
        elif role(l.sound) == "bass":
            play += dj2
        elif l.sound == "strum":
            play += dj
        out.append(replace(l, bars=sorted(play), follow_energy=False))
    out += [
        part("strum", "X.....x.x...x.x.", bars("intro", "end") + verse, -5, "guitar", length=4),
        part("strum", "x...x.x.x.x.x.x.", lift + build, -8, "driving guitar", length=2.5),
        *((part("banjo", "x.xxx.xxx.xxx.xx", late + lift, -15, "picked banjo", notes="A", octave=4, length=1.5, pan=0.35),
           part("fiddle", "X...............", late + bars("end"), -15, "long fiddle", notes="5", octave=4, length=16),
           part("fiddle", "X.......x.......", lift + build, -12, "fiddle", notes="R5", octave=5, length=8)) if country else
          (part("guitar", "x..x..x.x..x..x.", late + lift, -15, "picked guitar", notes="A", octave=4, length=2.5, pan=0.35),
           part("piano", "X.......x.......", late + bars("end"), -10, "slow piano", length=8),
           part("piano", "X..x..x...x.x...", lift + build, -8, "piano", length=3),
           part("piano", "X.......X.......", lift + build + drop, -10, "piano left hand", notes="R", octave=2, length=7))),
        part("pad", "X...............", verse + lift + build + drop + bars("intro", "end", "dj"), -19, "air pad", length=16.5),
        part("supersaw", "X...............", drop, -16, "wide chords", length=16),
        part("supersaw", "x.x.x.x.x.x.x.x.", build, -12, "rising chords", octave=4, length=1.6),
        part("sub", "X.......x.......", lift, -10, "soft bass", notes="R", octave=1, length=7),
        part("kick", "X...X...X...X...", lift[2:], -9, "light kick"),
        part("clap", "....x.......x...", lift, -9, "light claps"),
        part("clap", "x...x...x...x...", build, -6, "claps on every beat"),
        part("shaker", "x.x.x.x.x.x.x.x.", late + lift + build, -17, "light shaker", pan=-0.25),
        part("crash", "X...............", [b for s in drops for b in range(s.start, s.end, 8)] + [s.start for s in sections if s.kind == "lift"], -15, "crash"),
        part("snareroll", "............x.xX", fills, -10, "fill"),
        part("impact", "X...............", [s.start for s in drops], -11, "impact"),
        part("riser", "x...............", [s.start - 1 for s in sections if s.kind in ("verse", "lift") and s.start > 0], -22, "air", length=16),
    ]
    return out + _rolls(builds)


def _rolls(builds: list[Section]) -> list[Layer]:
    """Snare rolls that keep doubling, and a rising noise, into the empty last bar of each build."""
    out = []
    for s in builds:
        n = s.end - 1 - s.start
        for b in range(s.start, s.end - 1):
            left = s.end - 1 - b
            pat = "x...x...x...x..." if left > n * 0.6 else "x.x.x.x.x.x.x.x." if left > 1 else "xxxxxxxxxxxxXXXX"
            out.append(Layer("snareroll", pat, gain_db=-20 + 8 * (1 - left / max(1, n)), bars=[b], name="build roll", follow_energy=False))
        k = min(4, n)
        out.append(Layer("riser", "x...............", length=16 * k, gain_db=-14, bars=[s.end - 1 - k], name="build riser", follow_energy=False))
    return out


def breaks(sections: list[Section], riff: int = PHRASE) -> set[int]:
    """The bar in a big drop where the drums and bass stop and she leads the crowd into the chorus."""
    return {s.start + riff - 1 for s in sections if s.kind == "drop" and s.end - s.start >= riff + PHRASE}


def crowd_drop(parts: list[Layer], sections: list[Section], drop: Drop = DROPS["edm"], rhythm: str = ANTHEM, riff: int = PHRASE,
               cast: Cast | None = None) -> list[Layer]:
    """Turn a pile of parts into a drop. Measured from 13 drops in two DJ sets and two hits: one short
    riff that hardly changes, chords with real body, no long chords under the kick; drums and bass stop
    for the last bar of the riff while it plays on, and step back at the end of every other eight."""
    drops = [s for s in sections if s.kind == "drop"]
    inside = {b for s in drops for b in range(s.start, s.end)}
    stop = breaks(sections, riff)
    turns = {b for s in drops for b in range(s.start + PHRASE - 1, s.end - 1, PHRASE)} - stop
    land = [s.end for s in drops if s.end < sections[-1].end]  # every drop ends on a hit, not in mid-air
    thick = ("held chords", "wide chords", "air pad", "piano left hand")
    out = []
    kick = next((l for l in parts if l.sound in KICKS), None)
    low = next((l for l in parts if role(l.sound) == "bass" and l.name != "groove " + l.sound), None)
    for l in parts:
        own = l.notes == "C" and l.sound != "strum" and role(l.sound) == "music" and l.name == l.sound and l.pattern != ANTHEM  # the body plays the chords now
        own = own or (cast is not None and role(l.sound) == "music" and l.name == l.sound)  # one set of chords, one tune: the style's other instruments wait outside
        gone = inside if l.name in thick or own else stop | turns if role(l.sound) in ("drums", "bass") and l.sound not in ("snareroll", "crash") else set()
        mine = [b for b in l.bars or [] if b not in gone]
        if cast and l.sound in KICKS and l.name == l.sound and l.pattern.upper() == "X...X...X...X...":  # a skip into every fourth bar's end: a kick that never varies is a click track
            skip = {b for s in drops for b in range(s.start + 3, s.end, 4)}
            out.append(replace(l, pattern="X...X...X...X.x.", bars=[b for b in mine if b in skip], name="kick skip"))
            mine = [b for b in mine if b not in skip]
        out.append(replace(l, bars=mine))
    late = sorted(b for s in drops for b in range(s.start + PHRASE, s.end) if b not in turns | stop)
    end = [s.end - 1 for s in drops]
    quiet = dict(follow_energy=False)
    sound, octave, length = cast.body if cast and cast.body else drop.body
    even = lambda x: 20 * float(np.log10(match_gain(x, "supersaw")))  # noqa: E731
    voicing = "R" if sound == "power" else "J" if drop.rich and not cast else "C"
    twist = {b for s in drops for b in range(s.start, s.end) if (b - s.start) % PHRASE >= PHRASE // 2} if cast else set()  # bars 5-8 answer bars 1-4, they don't copy them
    varied = _vary(rhythm, drop)
    if cast and locks(rhythm):  # everybody hits one rhythm; the tune's turn is in the notes
        twist = set()
    elif not drop.riff:  # the tune shares the chords' rhythm, so only every other bar may leave it, and late
        twist = {b for b in twist if b - 1 in twist and b + 1 not in twist or b - 1 not in twist}
        varied = rhythm[:8] + varied[8:]
    out.append(Layer(sound, rhythm, notes=voicing, octave=octave, gain_db=-1 + even(sound), length=length, bars=sorted(inside - twist), name="chord body", **quiet))
    out.append(Layer(sound, varied, notes=voicing, octave=octave, gain_db=-1 + even(sound), length=length, bars=sorted(twist), name="chord body, varied", **quiet))
    if cast:
        out += _replies(cast, drop, drops, stop, turns, quiet, even, locks(rhythm))
    # it grows: the pros' upper middle is 1 dB louder after eight bars and 2 dB after twelve, and the last drop is no copy
    final = set(range(drops[-1].start, drops[-1].end)) if len(drops) > 1 else set()
    grown = sorted(b for s in drops for b in range(s.start + PHRASE, s.end) if b not in final)
    out.append(Layer(sound, rhythm, notes=voicing, octave=octave + 1, gain_db=(-5 if octave < 4 else -10) + even(sound), length=length, bars=[] if cast else grown, name="higher chords", **quiet))
    out.append(Layer(sound, rhythm, notes=voicing, octave=octave + 1, gain_db=-5 + even(sound), length=length, bars=sorted(b for b in final - stop if b >= drops[-1].start + PHRASE), name="last drop's higher chords", **quiet))
    extra, pattern, notes, up = drop.last
    out.append(Layer(extra, pattern, notes=notes, octave=up, gain_db=-9 + even(extra), length=16 if pattern.count(".") > 14 else 1.5, pan=0.25,
                     bars=[] if cast else sorted(final - stop), name=f"last drop's {extra}", **quiet))
    if drop.wide and not cast:
        out.append(Layer(drop.wide, "X...............", notes="C", octave=4, gain_db=-13 + even(drop.wide), length=16, bars=late, name="floating chords", **quiet))
    if kick:
        out += [replace(kick, pattern=(kick.pattern * 2)[:n] + "." * (16 - n), bars=where, name=name, **quiet)
                for n, where, name in ((8, sorted(turns), "half a bar of kick"), (12, end, "last bar of kick"))]
    if low:
        out.append(replace(low, pattern=(low.pattern * 2)[:8] + "." * 8, length=min(low.length, 4), bars=sorted(turns), name="half a bar of bass", **quiet))
    floor = kick is not None and kick.pattern.lower()[::4] == "xxxx"
    out.append(Layer("ride", "x.x.x.x.x.x.x.x.", gain_db=-3, pan=-0.12, bars=late, name="ride", **quiet) if floor
               else Layer("tambourine", "..x...x...x...x.", gain_db=-9, pan=-0.12, bars=late, name="tambourine", **quiet))
    out += [
        Layer("impact", "X...............", gain_db=-9, bars=land, name="landing", **quiet),
        Layer("crash", "X...............", gain_db=-10, bars=land, name="landing crash", **quiet),
        Layer(sound, "X...............", notes="R" if sound == "power" else "C", octave=octave, gain_db=-6 + even(sound), length=12, bars=land, name="landing chord", **quiet),
        Layer("sub", "X...............", notes="R", octave=1, gain_db=-6, length=12, bars=land, name="landing bass", **quiet),
        Layer("clap", "..............xx", gain_db=-9, bars=[b for s in drops for b in range(s.start + 3, s.end, 4) if b not in stop | turns], name="clap pick-up", **quiet),
        Layer("riser", "x...............", length=16, gain_db=-14, bars=sorted(stop | set(end[:-1])), name="back-in sweep", **quiet),
        Layer("impact", "X...............", gain_db=-11, bars=sorted(b + 1 for b in stop), name="back-in impact", **quiet),
    ]
    for l in [l for l in out if l.name.endswith("higher chords")]:  # keep to the rhythm of the chords below
        out.append(replace(l, pattern=varied, bars=[b for b in l.bars if b in twist]))
        out[out.index(l)] = replace(l, bars=[b for b in l.bars if b not in twist])
    build = {b for s in sections if s.kind == "build" for b in range(s.start, s.end)}
    split = []
    for l in out:  # builds: drums as loud as the voice, and no bass at all, so that its return is the drop
        louder = 9 if l.name == "build roll" else 5 if role(l.sound) == "drums" else 0
        gone = role(l.sound) == "bass"
        if (louder or gone) and build & set(l.bars):
            split.append(replace(l, gain_db=l.gain_db + louder, bars=[] if gone else [b for b in l.bars if b in build]))
            l = replace(l, bars=[b for b in l.bars if b not in build])
        split.append(l)
    out = split
    for s in (s for s in sections if s.kind == "build"):
        n = min(4, s.end - 1 - s.start)
        out.append(Layer("uplifter", "x...............", notes="R", octave=3, length=16 * n, gain_db=-17, bars=[s.end - 1 - n], name="climbing note", **quiet))
    return out


def turned(p: str) -> str:
    """A riff's fourth bar: its first half twice, so that it asks where the others answer."""
    return p[:8] + (p[:8] if p[8:] != p[:8] else "X.X.X.X.")


@dataclass(frozen=True)
class Party:
    """A drop with four things in it: a beat, one bass that moves, one short stab, and her. "Too much instruments and not
    enough beat" (the user); three pros' drops have two or three notes sounding. Patterns are 16ths of a bar."""
    kick: tuple[str, str]
    clap: tuple[str, str]
    bass: tuple[str, str, str, int, float]  # sound, pattern, notes, octave, length
    stabs: tuple[tuple[str, str, str, int, float], ...]  # one per line-up of the style, so the song chooses
    top: tuple = (("openhat", "..X...X...X...X.", -5), ("hat", "x.xxx.xxx.xxx.xx", -15))  # sound, pattern, dB against the kick
    later: tuple = (("ride", "x.x.x.x.x.x.x.x.", -6),)  # joins after eight bars, and from the start of the last drop
    loud: tuple[float, float, float] = (12.0, 9.0, 0.0)  # drums, bass, stab: dB against the voice
    bright: float = 0.0  # dB more (or less) air than PARTY_TONE
    joined: bool = False  # the bass moves with the riff (FERDYN, VAVO); else it has a groove of its own
    band: float = -5.0  # dB: the song's own band in the drop, against the stab, chopped to its rhythm. Left at a share of its old level it lay 20 dB
    # under the synths, and the drop was "not aligned with the song" and "instruments just thrown in"
    chop: float = 0.5  # what is left of that band between the hits
    bed: float | None = None  # dB against the stab: the same sound held under it, swelling back after every kick. In seven professional sources the music of a
    # drop never falls more than 8 to 19 dB (typically 11) between its hits; stabs alone fell 19 in the mix, 40 by themselves: "instruments just thrown in"
    growl: float = 0.35  # how much of the bass is buzz: a festival bass snarls, a house bass hums


FLOOR, HANDS = ("partykick", "X...X...X...X..."), ("bigclap", "....X.......X...")
SHAKE, CONGA, TAMB = ("shaker", "x-xxx-xxx-xxx-xx", -11), ("conga", "..x....x..x.x...", -9), ("tambourine", "..x...x...x...x.", -9)
OPEN, HATS = ("openhat", "..X...X...X...X.", -8), ("hat", "x-xxx-xxx-xxx-xx", -10)
_HIT = "X..X..X...X.X..."
PARTY: dict[str, Party] = {
    # wide saws, air on top
    "edm": Party(FLOOR, HANDS, ("bass", "..X-..X-..X-..Xx", "R", 1, 1.0), (("supersaw", _HIT, "C", 4, 0.9), ("anthem", _HIT, "C", 4, 0.8), ("supersaw", "X..X..X..X..X.X.", "C", 4, 0.9)), (OPEN, HATS), loud=(12.5, 7.5, 11.5), bed=-5.0, joined=True, growl=0.3, bright=0.0),
    # round and warm: piano, long bass notes, tambourine
    "progressive_house": Party(("clubkick", "X...X...X...X..."), ("clap", "....X.......X..."), ("sub", "..X...X...X...X.", "R", 1, 1.8), (("piano", "X..X..X..X..X...", "C", 4, 2.0), ("guitar", "X..X..X..X..X...", "C", 3, 1.5), ("strings", "X.....X...X.....", "C", 4, 3.0)), (TAMB, HATS), (OPEN,), loud=(10.5, 7.0, 5.5), joined=True, growl=0.15, bright=-1.0),
    # a stomp under big saws; the guitars are the song's own (Party.band). Only synths lead professional country drops, and a made-up slide guitar
    # was heard as "electric piano or something"
    "country_edm": Party(FLOOR, ("snare", "....X.......X..."), ("bass", "..X...X...X..XX.", "R5R5", 1, 1.2), (("supersaw", _HIT, "C", 4, 0.9), ("anthem", _HIT, "C", 4, 0.8), ("supersaw", "X..X..X..X..X.X.", "C", 4, 1.2)), (("tambourine", "..X...X...X...X.", -5), SHAKE), (OPEN,), loud=(11.5, 7.0, 11.0), bed=-5.0, joined=True, growl=0.25, band=0.0, chop=0.6),
    # a club record: organ bass, piano, hands and congas all the way
    "house": Party(("clubkick", "X...X...X...X..."), HANDS, ("organbass", "..X..XX...X..XX.", "RRR8", 1, 1.3), (("piano", _HIT, "J", 4, 1.3), ("organ", "..X..X....X..X..", "J", 4, 1.0), ("stab", "..X..X....X..X..", "J", 4, 1.0)), (("openhat", "..X...X...X...X.", -6), SHAKE), (TAMB, CONGA), loud=(11.0, 7.5, 5.5), growl=0.12, bright=-2.5),
    # dry and low: the bass is the tune
    "tech_house": Party(FLOOR, ("clap", "....X.......X..."), ("donk", "..X..X.X..X..XX.", "RR8RR8", 1, 1.3), (("stab", "......X......X..", "C", 4, 1.0), ("horn", "......X......X..", "C", 3, 1.2), ("marimba", "..X..X.....X..X.", "A", 4, 1.0)), (("shaker", "x-xxx-xxx-xxx-xx", -8), ("rim", "...x..x...x..x..", -8)), (CONGA, OPEN), loud=(12.0, 10.0, 3.5), bright=-1.5),
    # dark and driving
    "techno": Party(FLOOR, ("clap", "............X..."), ("reese", "..xX..xX..xX..xX", "R", 1, 0.9), (("stab", "...X..X.........", "C", 3, 1.0), ("hoover", "X.........X.....", "R", 3, 1.5), ("acid", "x.xxX.xx.xx.X.xx", "RR8R", 3, 1.0)), (("ride", "..x...x...x...x.", -6), ("hat", "xxxxxxxxxxxxxxxx", -14)), (SHAKE,), loud=(12.5, 9.0, 4.0), bright=-1.0),
    # a rolling bass and glittering sixteenths
    "trance": Party(FLOOR, ("clap", "....X.......X..."), ("bass", ".xXx.xXx.xXx.xXx", "R", 1, 0.8), (("pluck", "x.xxx.xxx.xxx.xx", "A", 5, 1.2), ("bell", "x.xxx.xxx.xxx.xx", "A", 5, 1.0), ("lead", "x.xxx.xxx.xxx.xx", "A", 4, 0.8)), (OPEN, ("ride", "x.x.x.x.x.x.x.x.", -10)), (SHAKE,), loud=(10.5, 6.5, 6.5), bed=0.0, bright=2.0),
    "hardstyle": Party(("hardkick", "X...X...X...X..."), HANDS, ("reversebass", "..X...X...X...X.", "R", 1, 2.0), (("lead", "X.....X.....X...", "C", 4, 2.0), ("hoover", "X.....X.....X...", "R", 4, 2.0), ("supersaw", "X.....X.....X...", "C", 4, 2.0)), loud=(12.0, 9.0, 3.0)),
    "dubstep": Party(("partykick", "X.........X....."), ("bigclap", "........X......."), ("wobble", "X..X..X...X.X...", "RRR8R", 1, 1.8), (("supersaw", "X.............X.", "C", 4, 2.0), ("orchhit", "X.............X.", "R", 3, 2.0), ("growl", "......X.....X.X.", "RR8R", 2, 1.2)), (("hat", "x.x.x.x.x.x.xxxx", -12),), (("ride", "x...x...x...x...", -8),), loud=(12.0, 10.0, 2.0)),
    "dnb": Party(("partykick", "X.........X....."), ("bigclap", "....X.......X..."), ("reese", "X..X..X...X..X..", "RRR8R", 1, 1.8), (("piano", "X..X..X.........", "C", 4, 1.2), ("stab", "X..X..X.........", "C", 4, 1.0), ("strings", "X.......X.......", "C", 4, 4.0)), (("hat", "x.xXx.xXx.xXx.xX", -9), ("ride", "x.x.x.x.x.x.x.x.", -13)), (SHAKE,), loud=(12.0, 9.0, 3.0)),
    # the chords are the drop
    "future_bass": Party(("partykick", "X.....X...X....."), ("bigclap", "........X......."), ("sub", "X..X..X.X..X..X.", "R", 1, 1.8), (("supersaw", "X..X..X.X..X..X.", "J", 4, 1.8), ("supersaw", "X.X...X.X...X.X.", "J", 4, 1.8), ("bell", "X..X..X.X..X..X.", "J", 5, 1.5)), (("hat", "x.x.x.xxx.x.xxxx", -12),), (("openhat", "..x...x...x...x.", -8),), loud=(10.0, 7.0, 7.0)),
    "ukgarage": Party(("clubkick", "X.........X....."), ("bigclap", "....X.......X..."), ("donk", "X..X..X...X..X..", "RR8RR5", 1, 1.3), (("organ", "...X..X.....X...", "J", 4, 1.0), ("stab", "...X..X.....X...", "J", 4, 1.0), ("vibes", "...X..X.....X...", "J", 4, 1.0)), (("hat", "..x...x.x.x...x.", -8), ("openhat", "......x.......x.", -8)), (SHAKE,), loud=(11.0, 9.0, 3.5)),
    "jersey_club": Party(("partykick", "X...X...X..X..X."), ("bigclap", "....X.......X..."), ("sub", "X..X..X.........", "R", 1, 2.0), (("pluck", "X..X..X...X.....", "C", 4, 1.0), ("bell", "X..X..X.........", "A", 5, 1.0), ("stab", "X..X..X.........", "C", 4, 1.0)), (("hat", "x.x.x.x.x.x.x.xx", -13),), (SHAKE,), loud=(11.5, 9.0, 3.0)),
}


# What the stab plays: a whole bar with a rhythm of its own, two or three of its hits between the beats. (22 of 23 professional drops have
# those; 58 taken apart play 5.4 hits a bar, so the festival riffs have five or six.) The song's own groove picks from its style's four.
RIFFS = {
    "edm": ("X..X..X...X..X..", "X.X..X..X..X..X.", "X..X..X..X..X...", "..X..X.X..X..X.."),
    "progressive_house": ("X..X..X..X..X.X.", "X..X..X.X..X..X.", "X.X..X..X.X..X..", "X..X.X..X..X.X.."),
    "country_edm": ("X..X..X..X....X.", "X.X..X..X..X....", "X..X....X..X.X..", "X..XX...X..X...."),
    "house": ("X..X..X.X..X..X.", "..X..X.X..X..X.X", "X..X..X..X..X.X.", "X.X..X...XX..X.."),
    "tech_house": ("......X..X...X..", "...X..X......X..", "..X..X.....X..X.", "...X..X..X......"),
    "techno": ("...X..X....X..X.", "X..X.......X..X.", "...X..X..X..X...", ".X....X..X....X."),
    "hardstyle": ("X..X..X..X..X...", "X..X..X...XX.X..", "X.X..X..X.X..X..", "X..X.X..X..X.X.."),
    "dnb": ("X..X..X..X......", "X..X..X....X..X.", "...X..X..X..X...", "X..X.....X..X..."),
    "future_bass": ("X..X..X.X..X..X.", "X..X.X..X..X.X..", "X.X..X..X..X..X.", "X..X..X..X.X..X."),
    "ukgarage": ("...X..X..X..X...", "X..X..X....X..X.", "...X..X....X.X..", ".X....X..X..X..."),
    "jersey_club": ("X..X..X..X..X...", "X..X..X.X..X....", "X..X..X...X.X..X", "X..X.X..X..X...."),
}
MOTIFS = ("hhmhlmh", "mhHhmhl", "hmhHhmm", "lmhmHhm", "HhhmhHh")  # the top line of a riff that has the floor, a note a hit: it stays, then it moves


def top_line(pattern: str, chords: list[Chord], tune: list[list], number: int = 0, before: tuple[str, ...] = ()) -> str:
    """The highest note of each hit of a riff: a voice of the chord that agrees with what is sung just then, in a shape that
    stays and then moves (pros: three different top notes a bar, and it moves on about every other hit).
    chords, tune: the bars it plays in. before: lines not to be said again. number: decides where two do equally well."""
    hits = [i for i, c in enumerate(pattern) if c != "."]
    cost = np.zeros((len(hits), 4))
    for c, bar in zip(chords, tune):
        for j, i in enumerate(hits):
            now = [round(x) % 12 for at, length, x in bar if at - 0.5 <= i + 0.5 < at + length]
            for k, sym in enumerate("lmhH"):
                p = round(12 * np.log2(_chord_freqs(c.at(i / 16), 5, sym, 0)[0] / 440) + 69) % 12
                for x in now:
                    d = min((p - x) % 12, (x - p) % 12)
                    cost[j, k] += {0: -0.5, 1: 1.0, 2: 0.4}.get(d, 0.0) / max(1, len(tune))
    best, rng = (1e9, ""), np.random.default_rng(number)
    for shape in product(range(4), repeat=len(hits)):
        moves = sum(a != b for a, b in zip(shape, shape[1:]))
        leap = sum(max(0, abs(a - b) - 2) for a, b in zip(shape, shape[1:]))
        value = (cost[range(len(hits)), shape].sum() + 0.3 * abs(moves - (len(hits) - 1) * 0.55) + 0.5 * abs(len(set(shape)) - 3) + 0.25 * leap + 0.1 * rng.random()
                 + (0.6 if "".join("lmhH"[k] for k in shape) in before else 0.0))
        best = min(best, (value, "".join("lmhH"[k] for k in shape)))
    return best[1]


HIGHER = -2.0  # dB against the stab: the same chord an octave up
UNDER_HER = -2.0  # dB against the stab: the riff's top line while somebody sings
GROWS = 2.5  # dB more of it from the ninth bar on (101 drops: the middle and the air gain 1 to 1.4 dB there)

CALLED = {"supersaw": "synth", "anthem": "big synth", "stab": "chord", "pluck": "plucked synth", "lead": "synth lead", "power": "power chord", "orchhit": "orchestra",
          "slide": "slide guitar", "strum": "guitar", "rhodes": "electric piano", "softlead": "soft synth", "bell": "bell"}


def party(parts: list[Layer], sections: list[Section], look: Party, take: int = 0, cast: Cast | None = None, front: Kit | None = None,
          riff: str = "", motif: int | tuple[str, ...] = 0, alone: frozenset[int] = frozenset(), chanted: frozenset[int] = frozenset()) -> list[Layer]:
    """Clear the drops and put a party in them. take: which of the style's stabs; cast: whose percussion joins in, on the song's own rhythm;
    riff: that stab's rhythm; alone: bars nobody sings in, where the riff has a top line to follow (motif: which); chanted: bars of the song's own
    drop, where its own chords and bass play and ours keep out."""
    drops = [s for s in sections if s.kind == "drop"]
    inside = {b for s in drops for b in range(s.start, s.end)}
    out = [replace(l, bars=[b for b in l.bars if b not in inside]) if l.bars is not None else l for l in parts]
    fill = {b for s in drops for b in range(s.start + PHRASE - 1, s.end, PHRASE)}  # the last beat of eight bars is a fill. No more: in 101 drops bar 8 loses 0.2 dB
    plain = sorted(inside - fill)
    later = [b for b in plain if any(s.start <= b < s.end and (s is drops[-1] or b - s.start >= PHRASE) for s in drops)]
    ones = sorted({b for s in drops for b in range(s.start, s.end, PHRASE)})
    fill = sorted(fill)
    end = [b for b in plain if len(drops) > 1 and b >= drops[-1].start]  # the last drop: same party, more people
    hit = lambda sound, pattern, db, bars, name, **k: Layer(sound, pattern, gain_db=db, bars=list(bars), name=name, follow_energy=False, **k)  # noqa: E731
    (kick, kicks), (clap, claps) = look.kick, look.clap
    out += [hit(kick, kicks, 0, plain, "drop kick"), hit(kick, kicks[:12] + "....", 0, fill, "drop kick, stepping out"),
            hit(clap, claps, -5, plain, "drop clap"), hit(clap, claps[:13] + "x" + "XX", -7, fill, "drop clap, rolling in"),
            hit("crash", "X...............", -6, ones, "drop crash"), hit("impact", "X...............", -4, ones, "drop impact"),
            hit("tom", "..........X.xXXX", -9, fill, "drop fill")]
    lands = [s.start for s in drops]  # the first hit opens wider than the ones after it. No more than this: at +1 dB the limiter took 4 dB of bass out of it
    out.append(hit("crash", "X...............", -12, lands, "drop lands"))
    out += [hit(x, p, db, plain, f"drop {x}", pan=0.12) for x, p, db in look.top] + [hit(x, p, db, later, f"drop {x}, later", pan=-0.25) for x, p, db in look.later]
    out += [hit(x, p[:12] + "....", db, fill, f"drop {x}, stepping out", pan=0.12) for x, p, db in look.top]  # the air stays; only the last beat is the fill's
    out += [hit(x, p, db - 3, sorted({*later, *(b for b in plain if b in chanted)}), f"drop {x}, more of it", pan=-0.3) for x, p, db in look.top]  # a song's own drop has little air of its own
    out.append(hit("riser", "x...............", -12, fill, "drop sweeps into the next eight", length=15))
    if cast and cast.drums[0] not in {x for x, _, _ in look.later}:
        out.append(hit(cast.drums[0], cast.drums[1], -12, later, f"drop {cast.drums[0]}", pan=0.3))
    stab = look.stabs[take % len(look.stabs)]
    if front:  # somebody asked for this instrument by name
        stab = (front.chords[0], stab[1] if stab[2] in "CJ" else _HIT, "C", front.chords[1], 1.5)
    elif riff and stab[2] in "CJ":
        stab = (stab[0], riff, stab[2], stab[3], min(stab[4], 1.7))
    # The riff says the same thing three times and answers in the fourth bar (58 pro drops: 0.8 like four bars before; ours turned round for
    # bars 5 to 7 and came to 0.1). A clap picks up into bar 5; a bass with a groove of its own answers itself from the second eight on.
    place = {b: b - s.start for s in drops for b in range(s.start, s.end)}
    answers = {b for b in plain if place[b] % 4 == 3}
    out.append(hit(clap, "." * 14 + "xX", -6, [b for b in plain if place[b] % PHRASE == 3], "drop clap, picking up"))
    low = (look.bass[0], "X" + stab[1][1:], *look.bass[2:4], 0) if look.joined and riff and stab[1] == riff else look.bass
    if low[0] == "bass":
        low = ("partybass", *low[1:])
    for (sound, pattern, notes, octave, length), name in ((low, "drop bass"), (stab, "drop stab")):
        other = {b for b in plain if (place[b] >= PHRASE or b in end) and place[b] % 2} if name == "drop bass" and low is look.bass else answers
        for pat, bars, more in ((pattern, [b for b in plain if b not in other], ""), (turned(pattern), sorted(other), ", answering"), (pattern[:12] + "." * 4, fill, ", stepping out")):
            out.append(hit(sound, pat, 0, bars, name + more, notes=notes, octave=octave, length=length))
    sound, pattern, notes, octave, length = stab
    if notes in "CJ":
        lines = motif if isinstance(motif, tuple) else (MOTIFS[motif % len(MOTIFS)],) * 2 + (MOTIFS[motif % len(MOTIFS)][::-1],)
        lines = (*lines, *lines)[:6]
        if look.joined and sound in ("supersaw", "anthem"):  # festival saws ring an octave higher than ours did (the middle of their notes: E5 to G5, ours C#5)
            for pat, bars in ((pattern, [b for b in plain if b not in answers]), (turned(pattern), sorted(answers)), (pattern[:12] + "....", fill)):
                out.append(hit(sound, pat, HIGHER, bars, "drop stab, an octave up", notes=notes, octave=octave + 1, length=length))
        ends = [b for b in fill if b not in chanted]
        out.append(hit(sound, pattern, 1, ends, "drop riff's top line, into the next eight", notes=lines[1], octave=octave + 1, length=length))
        asks = [b for b in plain if b not in answers]
        who = (pattern, [b for b in asks if not place[b] % 2], ""), (pattern, [b for b in asks if place[b] % 2], ""), (turned(pattern), sorted(answers), ", answering")
        for k, up in enumerate(lines):  # from the ninth bar on the tune is another one, over the same riff
            pat, bars, name = who[k % 3]
            bars = [b for b in bars if (place[b] % (2 * PHRASE) >= PHRASE) == (k >= 3)]
            sung = [b for b in bars if b not in alone]
            out.append(hit(sound, pat, 1, [b for b in bars if b in alone], "drop riff's top line" + name, notes=up, octave=octave + 1, length=length))
            for db, where in ((UNDER_HER, [b for b in sung if b not in later]), (UNDER_HER + GROWS, [b for b in sung if b in later])):
                out.append(hit(sound, pat, db, where, "drop riff's top line, under the singer" + name, notes=up, octave=octave + 1, length=length))
    if look.bed is not None and not front:
        held = (sound, octave) if notes in "CJ" else ("supersaw", 4)  # an arpeggio runs over long chords (trance)
        out.append(hit(held[0], "X.......X.......", look.bed, plain, "drop stab's held chord", notes="C", octave=held[1], length=7.8))
    out.append(hit(sound, turned(pattern), -7, [b for b in end if b - drops[-1].start >= PHRASE], "last drop's stab", notes=notes, octave=octave + 1, length=length, pan=-0.2))
    if chanted:
        out = [replace(l, bars=[b for b in l.bars if b not in chanted]) if l.bars and role(l.sound) in ("music", "bass") and l.sound not in ("riser", "uplifter", "impact") else l for l in out]
    return [l for l in out if l.bars is None or l.bars]


def _replies(cast: Cast, drop: Drop, drops: list[Section], stop: set[int], turns: set[int], quiet: dict, even, together: bool = False) -> list[Layer]:
    """The rest of the band: somebody who answers the tune where it leaves room, percussion that joins after
    eight bars, and a fill into every new eight."""
    sound, pattern, notes, octave, length = cast.answer
    gaps, ends = [], []  # whole bars the tune leaves alone, and the second halves of every fourth bar
    for s in drops:
        for b in range(s.start, s.end - 1):
            if together and s is not drops[-1]:
                continue
            if drop.says[(b - s.start) % 4] == "." and not together:
                gaps.append(b)
            elif room_for_answer(drop, b - s.start):
                ends.append(b)
    say = lambda p, bars, db, name: Layer(sound, p, notes=notes, octave=octave, gain_db=db + even(sound), length=length, pan=-0.15, bars=bars, name=name, **quiet)  # noqa: E731
    later = {b for s in drops for b in (range(s.start, s.end) if s is drops[-1] and len(drops) > 1 else range(s.start + PHRASE, s.end))} - stop - turns
    perc, beat = cast.drums
    fill, roll = cast.fill
    swap = sorted(turns)
    second = {b for s in drops for b in range(s.start, s.end) if (b - s.start) % PHRASE >= PHRASE // 2}
    up = lambda l: replace(l, octave=l.octave + 1, gain_db=l.gain_db - 2, bars=[b for b in l.bars if b in second], name="higher " + l.name) if role(sound) != "drums" and octave < 5 else replace(l, bars=[])  # noqa: E731
    low = lambda l: replace(l, bars=[b for b in l.bars if b not in second]) if octave < 5 else l  # noqa: E731
    gaps, ends = ([b for b in x if b in later] for x in (gaps, ends))  # the first eight bars are beat, bass and one tune
    whole, half = say(pattern, gaps, -1, "answer"), say("." * 8 + pattern[8:], ends, 0, "short answer")
    return [low(whole), up(whole), low(half), up(half),
            Layer(perc, beat, gain_db=-8, pan=0.3, bars=sorted(later), name=f"drop {perc}", **quiet),
            Layer(fill, roll, gain_db=-5, bars=swap[::2], name="fill", **quiet), Layer("tom", "........X.xxX.xx", gain_db=-5, bars=swap[1::2], name="tom fill", **quiet)]


def _vary(rhythm: str, drop: Drop) -> str:
    """Another rhythm for the same chords: the style's next one, or the same one with a push at the end."""
    others = [r for r in drop.rhythms if r != rhythm]
    return others[0] if others else rhythm[:12] + ("X.XX" if rhythm[12:] != "X.XX" else "XX.X")


def room_for_answer(drop: Drop, bar: int) -> bool:
    """Whether the tune stops halfway through this bar of a drop, for somebody else to finish the sentence."""
    return bar % 4 == 3 and "." not in drop.says


def dress(parts: list[Layer], sections: list[Section], palette: Palette, riff: int = PHRASE) -> list[Layer]:
    """Let the drops hint at this song's own instruments. The style's sounds stay in front, or every
    style of one song would sound the same; only an instrument the user asked for takes over."""
    kit, joins = palette.kit, palette.joins
    out = [replace(l, pattern=palette.rhythm) if l.pattern == ANTHEM else l for l in parts]
    if not kit:
        return out
    drops = [s for s in sections if s.kind == "drop"]
    inside = [b for s in drops for b in range(s.start, s.end)]
    last = [b for s in drops[-1:] for b in range(s.start, s.end)]
    bodies = [l for l in out if l.name == "chord body"] or [l for l in out if l.sound in ("supersaw", "warmpiano") and l.length < 8 and set(l.bars or []) & set(inside)]
    if not bodies:
        return out
    body = max(bodies, key=lambda l: l.gain_db)
    back = 0.0 if palette.front else COLOUR
    rhythm = [body] + [l for l in out if l.name == "chord body, varied"]

    def play(sound, pattern, notes, octave, gain, bars, name):
        level = body.gain_db + gain + back + 20 * float(np.log10(match_gain(sound, body.sound)))
        return Layer(sound, pattern, notes="R" if sound == "power" else notes, octave=octave, gain_db=level, length=min(body.length, 2.2) if any(pattern == l.pattern for l in rhythm) else 1.5,
                     bars=sorted(bars), follow_energy=False, name=name)

    if kit.chords[0] != body.sound:
        if palette.front:
            out = [replace(l, gain_db=l.gain_db - 4) if any(l is x for x in rhythm) else l for l in out]
        for l in rhythm:
            out.append(play(kit.chords[0], l.pattern, "C", *kit.chords[1:], set(l.bars or []) & set(inside if palette.front else last), f"{palette.main} chords"))
    if palette.front:
        out.append(play(*kit.texture, inside, f"{palette.main} runs"))
    if joins and palette.front:
        for l in rhythm:
            out.append(play(joins.chords[0], l.pattern, "C", joins.chords[1], joins.chords[2] - 4, set(l.bars or []) & set(last), f"{palette.second} chords"))
        out.append(play(*joins.texture[:4], joins.texture[4] - 1, [b for b in last if b - last[0] >= PHRASE], f"{palette.second} runs"))
    return out


def _club_parts(layers: list[Layer], sections: list[Section], extra: list[Layer], style: str, palette: Palette = Palette(), genre: str = "",
                motif: int | tuple[str, ...] = 0, alone: frozenset[int] = frozenset(), chanted: frozenset[int] = frozenset()) -> list[Layer]:
    """A dance remix's parts: the style's arrangement, one last chord, and whatever the user added."""
    drop, flow = drop_of(genre, style), FLOWS.get(genre, Flow())
    if style == "tropical":
        out = arrange_tropical(layers, sections)
    else:
        out = arrange_folk(layers, sections, genre == "country_edm") if style == "folk" else arrange_club(layers, sections, flow.groove, SCENES.get(genre, SCENES["edm"]))
        out = crowd_drop(out, sections, drop, palette.rhythm, flow.riff, palette.band(genre))
        if palette.guest and palette.made and genre not in PARTY:  # announce nobody who will not be there
            out += _introduce(palette, sections)
    out = dress(out, sections, palette, flow.riff)
    if genre in PARTY:
        out = party(out, sections, PARTY[genre], palette.cast, palette.band(genre), palette.kit if palette.front else None, palette.riff if palette.riff in RIFFS.get(genre, ()) else "", motif, alone, chanted)
    ring = [s.start for s in sections if s.kind == "ring"]  # one last chord, left to fade
    closing = palette.kit.ring if palette.kit else "warmpiano" if style == "tropical" else "piano"
    out += [Layer(closing, "X...............", notes="C", octave=3, gain_db=-9, length=30, bars=ring, follow_energy=False, name="last chord"),
            Layer("pad", "X...............", notes="C", octave=3, gain_db=-14, length=32, bars=ring, follow_energy=False, name="last chord pad")]
    singing = [b for s in sections if s.kind not in ("dj", "ring") for b in range(s.start, s.end)]
    out += [l if l.bars is not None else replace(l, bars=singing, follow_energy=False) for l in extra]
    return [l for l in out if l.bars]


def _introduce(palette: Palette, sections: list[Section]) -> list[Layer]:
    """Whoever leads the drop is heard before it, softly: an instrument out of nowhere never belongs."""
    lift = [b for s in sections if s.kind == "lift" for b in range(s.start, s.end)]
    pause = [b for s in sections[1:] if s.kind == "intro" for b in range(s.start, s.end)]
    x = palette.guest
    level = 20 * float(np.log10(match_gain(x, "supersaw")))
    part = lambda bars, db, name: Layer(x, palette.made.answer[1] if palette.made.answer[1].count(".") >= 8 else palette.rhythm, notes="C", octave=4,  # noqa: E731
                                        gain_db=db + level, length=2.5, pan=0.2, bars=bars, follow_energy=False, name=name)
    return [part(lift, -14, f"{x} before the drop"), part(pause, -11, f"{x} after the drop")]


def arrange(layers: list[Layer], sections: list[Section], electronic: bool, builds: bool, extra: set[int]) -> list[Layer]:
    """Give each part the bars it plays in."""
    has_drums = any(role(l.sound) == "drums" for l in layers)
    drop_bars = [s.start for p, s in zip([None, *sections], sections) if s.level == 3 and (p is None or p.level < 3 or (s.start - p.start) >= PHRASE)]
    build_bars = {b for s in sections if s.build for b in range(s.end - 1, s.end)} if builds else set()
    phase = next((s.start for s in sections if s.level > 0), 0) % PHRASE
    out = []
    for i, l in enumerate(layers):
        r = role(l.sound)
        need = 1
        if i not in extra and has_drums:
            if l.sound in BIG:
                need = 3
            elif electronic and not (l.sound in LIGHT_DRUMS or l.sound in SUSTAINED):
                need = 2
        play = [b for s in sections if s.level >= need for b in range(s.start, s.end)]
        if l.bars is not None:  # placed by hand
            out.append(l)
            continue
        if l.sound == "crash":
            out.append(replace(l, pattern="X" + "." * 15, bars=drop_bars, follow_energy=False))
            continue
        if build_bars and (l.sound in KICKS or r == "bass"):
            play = [b for b in play if b not in build_bars]  # the floor drops out just before the drop
        out.append(replace(l, pattern=_rotate(l.pattern, phase), bars=play, follow_energy=False))
    if any(l.sound in (*KICKS, "snare", "clap") for l in layers):  # signposts every time something changes: a fill before, a crash on, air rushing in
        turns = [s.start for p, s in zip(sections, sections[1:]) if p.level >= 2 and s.level >= 1 and not p.build]
        out.append(Layer("snareroll", "............x.xX", gain_db=-13, bars=[t - 1 for t in turns], follow_energy=False, name="fill"))
        if electronic:
            arrive = sorted({s.start for p, s in zip(sections, sections[1:]) if s.level >= 1})
            out.append(Layer("riser", "x...............", length=16, gain_db=-22, bars=[t - 1 for t in arrive], follow_energy=False, name="air"))
            out.append(Layer("crash", "X...............", gain_db=-17, bars=[t for t in arrive if t not in drop_bars], follow_energy=False, name="turn"))
    if builds and has_drums:
        ends = [s.end for s in sections if s.build]
        roll = [("x...x...x...x...", 4), ("x...x...x...x...", 3), ("x.x.x.x.x.x.x.x.", 2), ("xxxxxxxxxxxxXXXX", 1)]
        for pat, back in roll:
            out.append(Layer("snareroll", pat, gain_db=-9 - 2.0 * back, bars=[e - back for e in ends], follow_energy=False, name="build roll"))
        out.append(Layer("riser", "x...............", length=64, gain_db=-15, bars=[e - 4 for e in ends], follow_energy=False, name="build riser"))
        out.append(Layer("impact", "X...............", gain_db=-10, bars=ends, follow_energy=False, name="impact"))
    return [l for l in out if l.bars]


def _bar_curve(values: np.ndarray, bars: list[np.ndarray], sr: int, n: int, before: float, ramp: float = 0.03) -> np.ndarray:
    """Per-bar gains as a smooth automation curve."""
    curve = np.full(n, values[-1] if len(values) else before, dtype=np.float32)
    if bars:
        curve[: max(0, int(bars[0][0] * sr))] = before
    for v, b in zip(values, bars):
        curve[max(0, int(b[0] * sr)) : max(0, int(b[-1] * sr))] = v
    k = max(1, int(ramp * sr))
    c = np.cumsum(np.r_[np.full(k, curve[0]), curve, np.full(k, curve[-1])], dtype=np.float64)
    return ((c[k * 2 : k * 2 + n] - c[k : k + n]) / k)[:n].astype(np.float32) if len(c) >= 2 * k + n else curve


def _seasoning(parts: list[Layer]) -> float:
    """dB to hold the drums back by: a shaker or a conga on its own is seasoning, not a drum kit."""
    kit = {l.sound for l in parts if role(l.sound) == "drums"} - {"crash"}
    return 0.0 if not kit <= LIGHT_DRUMS else 10.0 if kit <= set(AIRY) else 3.0


def _db_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """What to multiply y by to make it as loud as x."""
    return float(np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def _loud_db(x: np.ndarray, sr: int, bars: list[np.ndarray], use: list[int]) -> float | None:
    """Typical level of a bus over the bars where it plays."""
    seg = [_db(x[:, int(bars[b][0] * sr) : int(bars[b][-1] * sr)]) for b in use if b < len(bars)]
    seg = [s for s in seg if s > -70]
    return float(np.median(seg)) if seg else None


def _follow(x: np.ndarray, sr: int, release: float) -> np.ndarray:
    """Loudness of a signal over time, 200 values a second, fast up and slow down."""
    hop = sr // 200
    m = x.shape[1] // hop + 1
    p = np.pad((x ** 2).mean(axis=0), (0, m * hop - x.shape[1])).reshape(m, hop).mean(axis=1)
    e = np.sqrt(np.convolve(p, np.ones(3) / 3, mode="same") + 1e-12)
    keep = np.exp(-1 / (200 * release))
    for i in range(1, m):
        e[i] = max(e[i], e[i - 1] * keep)
    return e


def _curve(gain: np.ndarray, sr: int, n: int) -> np.ndarray:
    hop = sr // 200
    return np.interp(np.arange(n), np.arange(len(gain)) * hop + hop / 2, gain).astype(np.float32)


# Loudness of each band of a finished, up-front lead vocal relative to its total, dB (measured from a
# hit remix). Slow songs' vocals are often mixed 8-9 dB duller than this on top, and sound far away.
VOCAL_TONE = (((100, 300), -4.0), ((300, 1000), -7.0), ((1000, 3000), -8.0), ((3000, 6000), -11.0), ((6000, 12000), -13.0))


def _match_tone(v: np.ndarray, sr: int, strength: float = 0.9) -> np.ndarray:
    """EQ a vocal toward VOCAL_TONE."""
    spec = np.zeros(4097)
    mono = v.mean(axis=0)
    frames = mono[: len(mono) // 8192 * 8192].reshape(-1, 8192)
    if not len(frames):
        return v
    power = (frames ** 2).mean(axis=1)
    frames = frames[power > 0.1 * np.percentile(power, 90)]  # only while singing
    spec = (np.abs(np.fft.rfft(frames * np.hanning(8192), axis=1)) ** 2).mean(axis=0)
    freq = np.fft.rfftfreq(8192, 1 / sr)
    share = lambda lo, hi: 10 * np.log10(spec[(freq >= lo) & (freq < hi)].sum() / (spec.sum() + 1e-12) + 1e-9)  # noqa: E731
    centre = [np.sqrt(lo * hi) for (lo, hi), _ in VOCAL_TONE]
    gain = np.clip([strength * (goal - share(lo, hi)) for (lo, hi), goal in VOCAL_TONE], -4, 9)
    curve = np.interp(np.log(np.maximum(freq, 20)), np.log(centre), gain)
    curve = np.where(freq > 13000, curve * np.clip(1 - (freq - 13000) / 5000, 0, 1), curve)  # no hiss boost
    ir = np.fft.fftshift(np.fft.irfft(10 ** (curve / 20)))[4096 - 1024 : 4096 + 1025] * np.hanning(2049)
    out = signal.oaconvolve(v, ir[None, :], axes=1)[:, 1024 : 1024 + v.shape[1]]
    return out.astype(np.float32)


def _level_vocal(v: np.ndarray, sr: int) -> np.ndarray:
    """A record-ready lead vocal: no rumble or mud, steady level, clear consonants and air."""
    n = v.shape[1]
    v = fx.highpass(v, sr, 100, order=2)
    v = _match_tone(v, sr)
    slow = _follow(v, sr, 0.6)  # ride the fader from line to line ...
    ref = np.percentile(slow, 80) + 1e-9
    rel = slow / ref
    v = v * _curve(np.clip(np.clip(rel, 0.05, None) ** -0.4, 0.7, 2.2) * np.clip((rel - 0.02) / 0.04, 0, 1), sr, n)
    fast = _follow(v, sr, 0.09)  # ... then a 3:1 compressor for the words themselves
    over = np.maximum(fast / (0.55 * ref), 1.0)
    v = v * _curve(over ** (1 / 3 - 1), sr, n)
    top = fx.highpass(v, sr, 3000, order=2)  # gentle harmonics on top: closeness lives up there
    v = v + 0.12 * fx.highpass(np.tanh(top / (np.percentile(np.abs(top), 99) + 1e-9)) * np.percentile(np.abs(top), 99), sr, 5000, order=2)
    ess = fx.highpass(v, sr, 6000, order=4)  # de-ess what the brightening made sharp
    ee = _follow(ess, sr, 0.04)
    lim = 0.8 * np.percentile(ee, 93)  # only the sharpest s and t sounds
    return (v + ess * (_curve(np.minimum(1, lim / np.maximum(ee, 1e-9)), sr, n) - 1)).astype(np.float32)


def _vocal_space(v: np.ndarray, sr: int, a: Analysis, amount: float, throws: list[float]) -> np.ndarray:
    """Room around the voice that never covers it: short, bright-ish, late, and ducked while singing.

    `throws`: moments (seconds) where the last word is thrown into a long echo.
    """
    beat = 60.0 / a.bpm
    n = v.shape[1]
    e = _follow(v, sr, 0.25)
    duck = _curve(1 / (1 + 2.0 * e / (np.percentile(e, 80) + 1e-9)), sr, n)
    send = fx.highpass(v, sr, 250, order=2)
    plate = fx.reverb(send, sr, size=1.1, mix=1.0, predelay=0.03, damp=8000)
    echo = fx.delay(send, sr, beat / 2, feedback=0.3, mix=1.0) - send
    out = (0.35 * plate + 0.22 * echo) * duck * amount / 0.25
    if throws:
        gate = np.zeros(n, dtype=np.float32)
        for t in throws:
            gate[max(0, int((t - 1.5 * beat) * sr)) : max(0, int(t * sr))] = 1
        word = send * gate
        out = out + 0.5 * (fx.delay(word, sr, 0.75 * beat, feedback=0.6, mix=1.0) - word)
    return out.astype(np.float32)


# ---------------------------------------------------------------- DJ intro and outro

def sung_lines(v: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """(start, end) in seconds of every sung line: words with no real breath between them."""
    hop = sr // 100
    m = v.shape[1] // hop
    env = np.sqrt((v[:, : m * hop].reshape(v.shape[0], m, hop) ** 2).mean(axis=(0, 2)))
    env = np.convolve(env, np.ones(5) / 5, mode="same")
    if not m or np.percentile(env, 90) < 1e-4:
        return []
    on = np.r_[False, env > 0.09 * np.percentile(env, 90), False]
    edges = np.flatnonzero(np.diff(on.astype(int)))
    out: list[list[float]] = []
    for a, b in zip(edges[::2] / 100, edges[1::2] / 100):
        if out and a - out[-1][1] < 0.22:  # a consonant, not a breath
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a > 0.12]


def word_gaps(v: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """(moment, how much voice is left: 0 silence, 1 no dip) between words: second best to a breath."""
    hop = sr // 100
    m = v.shape[1] // hop
    if m < 40:
        return []
    env = np.sqrt((v[:, : m * hop].reshape(v.shape[0], m, hop) ** 2).mean(axis=(0, 2)))
    env = np.convolve(env, np.ones(3) / 3, mode="same")
    low = signal.argrelmin(env, order=6)[0]
    left = [env[i] / (min(env[max(0, i - 20) : i].max(initial=0), env[i : i + 20].max(initial=0)) + 1e-9) for i in low]
    return [(i / 100, float(d)) for i, d in zip(low, left) if d < 0.8]


def cut_points(runs: list[tuple[float, float, float]], lines: list[tuple[float, float]], bar: float, total: float,
               gaps: list[tuple[float, float]] = ()) -> list[tuple[float, float, bool]]:
    """Where to really start and stop the singer, so that no line is chopped.

    runs: (when it plays, where it starts in the song, how long) for each unbroken stretch, in order.
    A stretch may start early to catch a pick-up, or late to skip the tail of a line it lands in; it may
    run on to finish a line, or stop before one it has no room for; where a line is too long for either,
    the cut goes between two words (gaps). Two stretches never overlap.
    Returns (start, end, chopped) in the song's seconds; chopped means no good place was in reach.
    """
    inside = lambda t: next(((p, q) for p, q in lines if p < t - 0.06 and q > t + 0.06), None)  # noqa: E731
    out = []
    free = 0.0  # when the singer last stopped, in the remix
    for k, (at, src, size) in enumerate(runs):
        chopped = False
        start = src
        if line := inside(src):
            lead, rest = src - line[0], line[1] - src
            back = out[-1] if out else None
            if back and at - lead < free - 0.01 and lead <= bar:  # is the line before it worth giving up for this one?
                shift = runs[k - 1][0] - runs[k - 1][1]
                last = [(p, q) for p, q in lines if back[0] <= p < back[1] and p + shift >= at - 1.5 * bar and q + shift > at - lead]
                said, lost = (at - lead - last[0][0] - shift, last[0][1] + shift - (at - lead)) if last else (0.0, 0.0)
                if last and said > max(0.35 * bar, 1.5 * lost):  # only the ring of its last word is in the way
                    out[-1] = (back[0], at - lead - 0.01 - shift, True)
                    free = at - lead - 0.01
                elif last and last[0][0] > back[0] + 0.1 and last[0][0] + shift <= at - lead + 0.05:
                    out[-1] = (back[0], last[0][0] - 0.03, back[2])
                    free = last[0][0] - 0.03 + shift
            if lead <= (2 if at - free > 3 * bar else 1) * bar and at - lead >= free - 0.01:
                start = line[0] - min(0.03, max(0.0, at - lead - free))
            elif rest <= 1.5 * bar and src + size > line[1]:
                start = line[1] + 0.02
            else:
                near = [g for g in gaps if max(line[0], src - min(bar, at - free)) <= g[0] <= src + bar / 2]
                # rather a word early, sung into the bar, than late; and rather a deep dip than a near one
                start = min(near, key=lambda g: max((src - g[0]) * 0.3, g[0] - src) / bar + g[1], default=(src, 1))[0]
                chopped = not near
        elif out:  # nothing to sing yet: leave the time to the line before
            start = max(src, min((p - 0.03 for p, q in lines if p >= src - 0.06 and p < src + size), default=src))
        end = src + size
        start = max(start, src + free - at) if out else start
        if line := inside(end):
            limit = end
            head, tail = end - max(line[0], start), line[1] - end
            room = total - (at + size)
            if k + 1 < len(runs):
                following = runs[k + 1]
                first = next((p for p, q in lines if q > following[1] + 0.06), following[1])
                room = following[0] - (at + size) + max(0.0, first - following[1])
                if following[0] - (at + size) > 0.01:  # leave her a breath before she comes back
                    room -= min(bar, following[1] - first if first < following[1] else 0.0)
            if tail <= min(room, bar) and (tail <= head or head > 1.5 * bar):
                end = min(line[1] + 0.05, limit + max(room, tail if k + 1 == len(runs) else 0.0))
            elif room < tail <= bar and head > max(0.35 * bar, 1.5 * tail):  # all but the ring of its last word is said: never throw that line away
                end, chopped = limit + max(room, 0.0), True  # (which only means a longer fade)
            elif head <= 1.5 * bar and line[0] > start + 0.1:
                end = line[0] - 0.03
            elif tail <= min(room, 2 * bar):
                end = min(line[1] + 0.05, limit + max(room, tail if k + 1 == len(runs) else 0.0))
            else:
                near = [g for g in gaps if max(start + 0.3, end - bar) <= g[0] <= min(line[1], end + min(room, bar / 2))]
                chopped = chopped or not near
                end = min(near, key=lambda g: 0.7 * abs(g[0] - limit) / bar + g[1], default=(end, 1))[0]
                if end < limit - 0.3 * bar:  # what follows that dip is one held word ("...you're DOWN"): sing it, and let it fade on the bar line
                    end, chopped = max((g[0] for g in near if g[0] > limit - 0.3 * bar), default=limit), True
        end = max(end, start)
        out.append((start, end, chopped))
        free = end + at - src
    return out


def _resequence(stems, sr, a: Analysis, order: list[int], sung: list[bool], under: list[int] | None = None) -> tuple[dict, Analysis]:
    """Play the song's bars in a new order, with the singer only where `sung` says so.

    The singer starts and stops between lines (see cut_points), wherever the bar lines fall.
    under: the bars everybody else plays meanwhile, where they are not the ones she sings (hold_loop).
    """
    under = under or order
    bars = a.bars()
    size = int(round((bars[0][-1] - bars[0][0]) * sr))
    x = int(0.012 * sr)
    n = size * len(order)
    src = [int(round(bars[b][0] * sr)) if b >= 0 else -1 for b in order]
    runs, i = [], 0  # unbroken stretches of singing
    while i < len(order):
        j = i + 1
        if order[i] >= 0 and sung[i]:
            while j < len(order) and sung[j] and order[j] == order[j - 1] + 1:
                j += 1
            runs.append((i * size / sr, src[i] / sr, (j - i) * size / sr))
        i = j
    cuts = cut_points(runs, sung_lines(stems["vocals"], sr), size / sr, n / sr, word_gaps(stems["vocals"], sr))
    out = {}
    for name, y in stems.items():
        buf = np.zeros((2, n + x), dtype=np.float32)
        pieces, i = [], 0
        while i < len(under) and name != "vocals":  # unbroken runs in one piece; cross-fade only where the order jumps
            j = i + 1
            if under[i] >= 0:  # (-1 is a bar of nothing, for the last notes to ring into)
                while j < len(under) and under[j] == under[j - 1] + 1:
                    j += 1
                pieces.append((i * size, int(round(bars[under[i]][0] * sr)), (j - i) * size, x))
            i = j
        if name == "vocals":
            pieces = [(int((at + a0 - s0) * sr), int(a0 * sr), int((a1 - a0) * sr), 8 * x if bad else x)
                      for (at, s0, _), (a0, a1, bad) in zip(runs, cuts) if a1 - a0 > 0.1]
        for on, s0, want, fade in pieces:
            if on < 0:
                s0, want, on = s0 - on, want + on, 0
            if s0 < 0:
                on, want, s0 = on - s0, want + s0, 0
            seg = y[:, s0 : s0 + want + x].copy()
            k = seg.shape[1]
            if k > 2 * fade:
                seg[:, :x] *= np.linspace(0, 1, x)
                seg[:, -fade:] *= np.linspace(1, 0, fade)
                k = min(k, buf.shape[1] - on)
                buf[:, on : on + k] += seg[:, :k]
        out[name] = buf[:, :n]
    beat = (bars[0][-1] - bars[0][0]) / 4
    seq = replace(a, beats=np.arange(len(order) * 4 + 1) * beat, downbeat=0, duration=n / sr,
                  chords=[a.chords[min(b if b >= 0 else order[max(0, i - 1)], len(a.chords) - 1)] for i, b in enumerate(order)] if a.chords else [])
    return out, seq


PLANS = {  # how a dance remix is put together (PLAYBOOK.md, section 2)
    "own drop": "the song has a drop of its own: its chorus builds up to it, and its wordless chant is the drop",
    "straight in": "the verse runs straight into the chorus over the beat; the build with the whole chorus comes later",
    "sing-along": "the whole chorus is the build, and the drop sings it again over the beat",
    "riff": "the whole chorus is the build, then the beat and the riff alone, then the singer on top",
}
ROOTS = {"slide guitar", "banjo", "acoustic guitar", "electric guitar"}  # songs that party from the first chorus


def choose_plan(flow: Flow, chants: list[tuple[int, int]], leads: str | None) -> str:
    """Which way of building suits this song and style. leads: the song's own main instrument."""
    if chants:
        return "own drop"
    if flow.riff:
        return "riff"
    return "straight in" if leads in ROOTS else "sing-along"


@dataclass
class Form:
    """A new running order: which original bar plays when, whether it is sung, and its sections."""
    order: list[int]
    sung: list[bool]
    sections: list[Section]
    own: set[int] = field(default_factory=set)  # bars that are the song's own drop: played as recorded, voices and all

    def add(self, bars: list[int], level: int, sung: bool = True, build: bool = False, kind: str = "") -> None:
        if bars:
            at = len(self.order)
            self.order += bars
            self.sung += [sung] * len(bars)
            self.sections.append(Section(at, at + len(bars), level, build, kind))


def _loop(first: int, last: int, count: int) -> list[int]:
    return [first + i % max(1, last - first) for i in range(count)]


def _best_stretch(part: list[int], sizes: tuple[int, ...], clean: set[int], voiced: set[int], early: bool = False) -> list[int]:
    """The stretch of a long verse worth keeping: the most singing, starting on a line, near the chorus (early: right after the last one)."""
    def worth(p, k):
        x = part[p : p + k]
        return 2.0 * np.mean([b in voiced for b in x]) + 0.6 * any(b in voiced for b in x[:4]) + 0.2 * (x[0] in clean) \
            + (0.6 * (p < 4) if early else 0.3 * (p + k == len(part))) + 0.05 * k
    spots = [(p, k) for k in sizes if k <= len(part) for p in range(len(part) % 4, len(part) - k + 1, 4)]
    if not spots or not voiced:
        return part[-max(sizes):] if len(part) > max(sizes) else part
    p, k = max(spots, key=lambda x: worth(*x))
    return part[p : p + k]


def _dance_round(form: Form, i: int, at: int, lo: int, hi: int, hook: int, opening: int, dj: bool, flow: Flow, plan: str,
                 chants: list[tuple[int, int]], clean: set[int], voiced: set[int], final: bool) -> None:
    """One trip from verse to drop. The chorus is always sung whole and in order: it is the build, the drop, or both.

    The drop is written first in a remixer's head, so here is what it holds: the riff alone if the style wants that, then
    the chorus (or the song's own chant), then the riff again to fill up the phrase. Never one line round and round."""
    chorus = list(range(lo, hi))
    riff = lambda k: _loop(hook, hook + 4, k)  # noqa: E731
    straight = plan == "straight in" and i == 0
    # ---- what leads up to it
    if straight:
        lead, build = [], []
    elif len(chorus) >= 12:
        lead, build = chorus[:-flow.build], chorus[-flow.build :]
        if len(lead) > PHRASE:
            lead, build = chorus[-2 * PHRASE :][: 2 * PHRASE - flow.build], build
    else:  # a short chorus is the build; what leads up to it is the lift
        room = lo - max(at, opening + 4 if not i else at)
        extra = PHRASE if room >= PHRASE else 4 if room >= 4 else 0
        lead = list(range(lo - extra, hi - flow.build))
        build = chorus[-flow.build :]
    verse = list(range(at, lead[0] if lead else build[0] if build else lo))
    if i == 0 and not dj:
        before, verse = [b for b in verse if b < opening], [b for b in verse if b >= opening]
        spare = len(verse) % 4 if len(before) + len(verse) % 4 <= PHRASE + 3 else 0  # an odd bar goes to the intro
        verse, before = verse[spare:], before[-PHRASE:] + verse[:spare]
        before = before[len(before) % 4 :] if len(before) > 4 and not any(b in voiced for b in before[: len(before) % 4]) else before
        if len(before) >= 4:
            form.add(before, 1, kind="intro")
        else:  # the song starts with a voice: give the floor four bars to find the beat
            form.add(riff(4), 1, sung=False, kind="intro")
    elif i and plan != "straight in":
        form.add(_loop(verse[0], verse[0] + 4, 4) if len(verse) >= 4 else _loop(lo, lo + 4, 4), 1, sung=False, kind="intro")
    rolling = i > 0 and plan == "straight in"  # the beat stays under the second verse
    if len(verse) > 4:  # stray bars go where the verse is cut anyway: this one carries straight on from the chorus
        verse = verse[: len(verse) // 4 * 4] if rolling else verse[len(verse) % 4 :]
    if len(verse) > 8:
        verse = _best_stretch(verse, (8,) if rolling else (8, 12, 16), clean, voiced, early=rolling)
    if straight and len(verse) >= 8:
        verse, build = verse[:-4], verse[-4:]
    if not i or len(verse) >= 4:  # a bar or two between intro and lift is only a stumble
        form.add(verse, 2 if rolling else 1, kind="verse")
    form.add(lead, 2, kind="lift")
    form.add(build, 2, build=True, kind="build")
    # ---- the drop
    size = flow.last if i else flow.first  # the last one is the biggest
    order, sung = riff(flow.riff), [False] * flow.riff
    if plan == "own drop" and chants:
        # What follows the chorus in the song follows it here: cut to a later chant and it comes in halfway through a phrase, under another line.
        a, b = min(chants, key=lambda r: (abs(r[0] - hi) > 3, chants.index(r)))
        a = hi if abs(a - hi) <= 3 else a
        k = int(np.clip(round((b - a) / PHRASE), 1, 2)) * PHRASE
        order, sung = list(range(a, a + k)), [True] * k
        chorus = chorus[-PHRASE:]
        form.own |= set(range(len(form.order), len(form.order) + k))
        size = max(size, k + PHRASE)
    order, sung = order + chorus[-2 * PHRASE :], sung + [True] * min(len(chorus), 2 * PHRASE)
    fill = -len(order) % PHRASE
    if len(order) + fill < size:
        fill += PHRASE
    order, sung = order + riff(fill), sung + [False] * fill
    if len(order) < size:  # a long last drop: the chorus's own last eight bars once more
        order, sung = order + chorus[-PHRASE:], sung + [True] * PHRASE
    where = len(form.order)
    form.add(order, 3, kind="drop")
    form.sung[where:] = sung


def make_form(sections: list[Section], first_sung: int, n_bars: int, intro: int, outro: int, club: bool,
              drop_bars: int, hooks: dict[int, int] | None = None, last_sung: int | None = None, bars_available: int = 0, style: str = "festival",
              clean: set[int] | None = None, voiced: set[int] | None = None, flow: Flow | None = None, slow: bool = False,
              plan: str = "", chants: list[tuple[int, int]] = ()) -> Form:
    """The running order.

    intro/outro: extra DJ bars made from the song's own music. The song's original slow intro
    becomes the bed of the new one, and the groove carries on when the singer comes in.
    club: (verse without drums -> lifted chorus -> build -> drop) twice.
    last_sung: the bar of the singer's very last word; a dance remix closes on that line and
    rings out over whatever the recording has after it (up to bars_available), or silence (-1).
    clean: bars that begin between two sung lines: the good places to jump to.
    voiced: bars with singing in them; long stretches without are not worth a dancer's patience.
    hooks: for a chorus starting at bar b, the first bar of its best four-bar melody.
    slow: at a slow pulse bars are long; half as many bring the first drop after a minute, not two.
    plan: one of PLANS; chants: where the song's own wordless drop is (find_chants).
    """
    form = Form([], [], [])
    plan = plan or ("riff" if flow and flow.riff else "sing-along")
    flow = flow or Flow(first=drop_bars, last=drop_bars + PHRASE)
    start, end = 0, n_bars
    loud = next((s for s in sections if s.level == 3), sections[-1])
    span = min(PHRASE, loud.end - loud.start)
    if intro:
        start = max([s.start for s in sections if s.start <= first_sung], default=0)
        start += (first_sung - start) // 4 * 4  # no waiting around: the singer arrives as the intro ends
        if any(s.start == first_sung + 1 for s in sections):
            start = first_sung + 1  # the first line leads into the phrase from the bar before
        head = _loop(max(0, start - PHRASE), start, intro) if start >= 4 else _loop(loud.start, loud.start + span, intro)
        form.add(head[: intro // 2], 1, sung=False, kind="dj" if club else "")
        form.add(head[intro // 2 :], 2, sung=False, kind="dj" if club else "")
    if outro and end - start > 8:
        end -= (end - start) % 4  # stray bars at the end would push the outro off the phrase

    todo = [replace(s, start=max(s.start, start), end=min(s.end, end)) for s in sections if s.end > start and s.start < end]
    if not club:
        for s in todo:
            form.add(list(range(s.start, s.end)), max(2, s.level) if intro and s.start == start else s.level, build=s.build)
    else:
        choruses: list[list[int]] = []  # neighbouring full sections are one chorus
        for s in todo:
            if s.level == 3:
                if choruses and choruses[-1][1] == s.start:
                    choruses[-1][1] = s.end
                else:
                    choruses.append([s.start, s.end])
        opening = max([s.start for s in todo if s.start <= first_sung + 1], default=start)
        at = start
        ends = [hi for _, hi in choruses]
        near = [(min((h for h in ends if abs(p - h) <= 3), default=p), q) for p, q in chants]  # a drop starts where its chorus ends
        chants = sorted(near, key=lambda r: (r[0] not in ends, r[0]))
        for i, (lo, hi) in enumerate(choruses[:2] if style != "tropical" else ()):
            hook = (hooks or {}).get(lo, lo)
            _dance_round(form, i, at, lo, hi, hook, opening, bool(intro), flow, plan, chants, clean or set(), voiced or set(), len(choruses) > 1 or i > 0)
            at = hi
        for i, (lo, hi) in enumerate(choruses[:2] if style == "tropical" else ()):  # two rounds; bridges and repeats are left out
            short = hi - lo < 2 * PHRASE and lo - PHRASE >= (at if i else max(at, opening) + 4)
            ready = lo - PHRASE if short else lo  # a short chorus is the build; what leads up to it is the lift
            verse = list(range(at, ready))
            hook = (hooks or {}).get(lo, lo)
            relaxed = style == "tropical"
            if relaxed and i == 0 and not intro:  # opens on the hook, played softly; the pick-up into her first line stays
                form.add(_loop(hook, hook + 4, 4 if slow else 8), 1, sung=False, kind="intro")
                verse = [b for b in verse if b >= opening]
            elif i == 0 and not intro:
                before = [b for b in verse if b < opening]
                verse = [b for b in verse if b >= opening]
                spare = len(verse) % 4 if len(before) + len(verse) % 4 <= PHRASE + 3 else 0  # an odd bar goes to the intro
                verse, before = verse[spare:], before[-PHRASE:] + verse[:spare]
                if len(before) >= 4:
                    form.add(before, 1, kind="intro")
                elif not relaxed:  # the song starts with a voice: give the floor four bars to find the beat
                    form.add(_loop(hook, hook + 4, 4), 1, sung=False, kind="intro")
            elif i and not relaxed:
                form.add(_loop(verse[0], verse[0] + 4, 4) if len(verse) >= 4 else _loop(lo, lo + 4, 4), 1, sung=False, kind="intro")
            if i and not relaxed and len(verse) > 4:
                verse = verse[len(verse) % 4 :]
            if len(verse) > (16 if relaxed and not slow else 8) and voiced:  # the stretch with most singing in it, near the chorus if it can be
                def worth(p, k):
                    part = verse[p : p + k]
                    return 2.0 * np.mean([b in voiced for b in part]) + 0.6 * any(b in voiced for b in part[:4]) \
                        + 0.2 * (part[0] in (clean or ())) + 0.3 * (p + k == len(verse)) + 0.02 * k
                spots = [(p, k) for k in ((8,) if slow else (12, 16) if relaxed else (8, 12, 16, 20, 24)) if k <= len(verse) for p in range(len(verse) % 4, len(verse) - k + 1, 4)]
                p, k = max(spots, key=lambda x: worth(*x))
                verse = verse[p : p + k]
            if relaxed and not i and not intro and (first := verse[0] if verse else opening) > 0:
                form.order[-1], form.sung[-1] = first - 1, True
            if not i or relaxed or len(verse) >= 4:  # a bar or two between intro and lift is only a stumble
                form.add(verse, 1, kind="verse")
            half = min(PHRASE // 2 if slow else PHRASE, (hi - ready) // 2)
            climb = half if relaxed else min(half, flow.build)
            form.add(list(range(ready, ready + 2 * half - climb)), 2, kind="lift")
            form.add(list(range(ready + 2 * half - climb, ready + 2 * half)), 2, build=True, kind="build")
            where = len(form.order)
            size = (drop_bars // 2 if i == 0 else drop_bars) if relaxed else flow.last if i else flow.first  # the last one is the biggest
            quiet = flow.riff if not relaxed else PHRASE if size >= 2 * PHRASE else size
            if not relaxed or size > quiet:  # the riff, then the chorus over the whole drop; cut_points finds her pick-up
                whole = max(4, min(16, (hi - hook) // PHRASE * PHRASE))
                sing = hook if whole >= PHRASE else max(lo, hi - PHRASE)  # never the same four bars over and over
                answer = hook + 4 if hook + 2 * 4 <= hi else hook  # a longer riff moves on instead of going round four times
                riff = _loop(hook, hook + 4, PHRASE) + _loop(answer, answer + 4, quiet - PHRASE)
                form.add(riff[:-1] + [max(0, sing - 1)] + _loop(sing, sing + max(PHRASE, whole), size - quiet), 3, sung=False, kind="drop")
            else:
                form.add(_loop(hook, hook + 4, size), 3, sung=False, kind="drop")
            for j in range(where, len(form.order)):
                form.sung[j] = (j - where) >= quiet
            at = hi
        if last_sung is None or last_sung < choruses[0][1]:
            form.add(_loop(hook, hook + 4, 4), 1, kind="end")
            last = -2
        else:
            first = max([s.start for s in sections if s.start <= last_sung], default=0)
            first = max(first, last_sung + 1 - PHRASE)
            if clean and first not in clean:  # come in on a line, not in the middle of one
                near = [b for b in clean if max(choruses[-1][0], last_sung - 12) < b <= last_sung - 2]
                first = min(near, key=lambda b: abs(b - first), default=first)
            if style != "tropical" and last_sung + 1 - first < 4:  # one bar is not an ending
                first = max(0, last_sung + 1 - PHRASE)
            form.add(list(range(first, last_sung + 1)), 1, kind="end")
            last = last_sung
        if not outro:
            form.add([b if 0 <= b < bars_available else -1 for b in (last + 1, last + 2)] if last >= 0 else [-1, -1], 1, kind="ring")
    if outro:
        tail = _loop(loud.start, loud.start + span, outro)
        form.add(tail[: outro // 2], 2, sung=False, kind="dj" if club else "")
        form.add(tail[outro // 2 :], 1, sung=False, kind="dj" if club else "")
        if club:
            form.add([-1, -1], 1, sung=False, kind="ring")
    return form


# ---------------------------------------------------------------- the hook

def find_hooks(vocal: np.ndarray, sr: int, a: Analysis, sections: list[Section]) -> tuple[dict[int, int], dict[int, list]]:
    """The singer's own melody, as notes a synth can play.

    Returns ({chorus start: first bar of its best 4-bar phrase}, {bar: [(step, steps long, midi), ...]}).
    """
    from .voice import snap_to_scale, track_pitch

    bars = a.bars()
    hooks: dict[int, int] = {}
    melody: dict[int, list] = {}
    merged: list[list[int]] = []
    for s in sections:
        if s.level == 3:
            if merged and merged[-1][1] == s.start:
                merged[-1][1] = s.end
            else:
                merged.append([s.start, s.end])
    for lo, hi in merged:
        hi = min(hi, lo + 16, len(bars))
        t0 = bars[lo][0]
        clip = vocal[:, int(t0 * sr) : int(bars[hi - 1][-1] * sr)]
        if hi - lo < 4 or not clip.size or np.abs(clip).max() < 1e-3:
            continue
        midi, times, _ = track_pitch(clip, sr)
        times = times + t0
        size = max(1, sr // 100)
        e = np.sqrt(np.array([np.mean(clip[:, i : i + size] ** 2) for i in range(0, clip.shape[1], size)]) + 1e-12)
        loud = np.interp(times - t0, np.arange(len(e)) * size / sr, e)
        midi = np.where(loud > 0.12 * np.percentile(e, 95), midi, np.nan)
        for b in range(lo, hi):
            step = (bars[b][-1] - bars[b][0]) / 8
            chord = a.chords[min(b, len(a.chords) - 1)] if a.chords else None
            notes: list = []
            for k in range(8):  # eighth notes: the outline of the tune, without the ornaments
                tones = chord.at(k / 8).triad if chord else set()
                w = midi[(times >= bars[b][0] + k * step) & (times < bars[b][0] + (k + 1) * step)]
                w = w[~np.isnan(w)]
                if len(w) < 0.4 * step / max(times[1] - times[0], 1e-6):
                    continue
                m = float(np.median(w))
                note = float(snap_to_scale(np.array([m]), a.key_root, a.mode)[0])
                if k % 4 == 0 and tones and round(note) % 12 not in tones:  # strong beats agree with the chord
                    near = min((c for c in range(int(m) - 4, int(m) + 6) if c % 12 in tones), key=lambda c: abs(c - m))
                    note = near if abs(near - m) <= 2 else note
                note = int(round(note))
                if notes and notes[-1][2] == note and notes[-1][0] + notes[-1][1] == 2 * k and notes[-1][1] < 6:
                    notes[-1][1] += 2
                else:
                    notes.append([2 * k, 2, note])
            melody[b] = [tuple(x) for x in notes]
        def worth(b):  # a phrase with a tune in it: many sung steps, several pitches, starting on the phrase
            ns = [n for i in range(4) for n in melody.get(b + i, [])]
            return sum(n[1] for n in ns) / 64 + 0.08 * min(5, len({n[2] for n in ns})) + (0.15 if (b - lo) % 8 == 0 else 0)
        best = max(range(lo, hi - 3, 4), key=worth)
        if worth(best) > 0.45:
            hooks[lo] = best
    return hooks, melody


# A tropical lead's rhythm through a four-bar phrase: (16th step, whose note). "h" is her tune, "u" answers it
# from the next chord note above. It pushes ahead of the beat against the bouncing chords; the last bar
# leaves room for the closing slide.
RIFF = (
    ((0, "h"), (3, "h"), (6, "u"), (8, "h"), (11, "u"), (14, "h")),
    ((0, "h"), (2, "h"), (3, "u"), (6, "u"), (8, "h"), (11, "h"), (14, "u")),
    ((0, "h"), (3, "h"), (6, "u"), (8, "u"), (11, "h"), (14, "u")),
    ((0, "h"), (3, "u"), (6, "h"), (8, "h"), (10, "u")),
)


def tropical_riff(phrase: list[list], key_root: int, mode: str, chords: list[Chord]) -> list[list]:
    """The sung tune re-played as a riff: her contour, in the five-note scale, on a syncopated rhythm.

    phrase: four bars of (step, steps long, midi). Returns four bars of (step, steps long, midi, fall-to or None).
    """
    home = key_root if mode == "major" else key_root + 3
    five = {(home + o) % 12 for o in (0, 2, 4, 7, 9)}
    sung = [(16 * i + at, note) for i, bar in enumerate(phrase) for at, _, note in bar]
    if not sung:
        return [[] for _ in phrase]
    middle = float(np.median([m for _, m in sung]))
    out = []
    for i, steps in enumerate(RIFF[: len(phrase)]):
        bar = []
        for j, (at, who) in enumerate(steps):
            tones = chords[i].at(at / 16).triad
            safe = {t for t in five if all((t - c) % 12 not in (1, 11) for c in tones)} or tones  # nothing a semitone off the chord
            past = [m for t, m in sung if t <= 16 * i + at]
            note = past[-1] if past else sung[0][1]
            while note - middle > 7:  # an octave slip in the pitch tracking would stick out
                note -= 12
            while middle - note > 7:
                note += 12
            allowed = tones & five or tones if at % 8 == 0 else safe
            note = min(range(int(note) - 6, int(note) + 7), key=lambda c: (c % 12 not in allowed, abs(c - note), c))
            if who == "u":
                note = next(c for c in range(note + 3, note + 16) if c % 12 in (tones & five or tones))
            end = steps[j + 1][0] if j + 1 < len(steps) else 16
            bar.append((at, min(end - at, 3), note, None))
        out.append(bar)
    if len(out) == 4:
        at, _, note, _ = out[3][-1]
        out[3][-1] = (at, 5, note, max(c for c in range(note - 9, note - 2) if c % 12 in tones))
    return out


def play_tropical(form: Form, melody: dict[int, list], a: Analysis, sr: int, n: int, palette: Palette = Palette()) -> np.ndarray:
    """Pan flutes and a soft pluck in octaves, gliding from note to note. Heard alone in the intro first."""
    bars = a.bars()
    out = np.zeros((2, n), dtype=np.float32)
    known = [x[2] for b in form.order for x in melody.get(b, [])]
    if not known:
        return out
    lift = 12 * int(np.round((76 - np.median(known)) / 12))
    last = [None, *(s for s in form.sections if s.kind == "drop")][-1]
    for s in form.sections:
        if s.kind not in ("drop", "intro"):
            continue
        lines: dict[tuple, list] = {}
        for p in range(s.start, s.end - 3, 4):
            if form.order[p + 1] != form.order[p] + 1:
                continue
            riff = tropical_riff([melody.get(form.order[p] + i, []) for i in range(4)], a.key_root, a.mode,
                                 [a.chords[min(p + i, len(a.chords) - 1)] for i in range(4)] if a.chords else [Chord(a.key_root, "maj" if a.mode == "major" else "min")] * 4)
            for i, bar in enumerate(riff):
                if form.sung[p + i] and s.kind != "drop":  # she has the tune now
                    continue
                step = (bars[p + i][-1] - bars[p + i][0]) / 16
                lines.setdefault(((p - s.start) // 8, form.sung[p + i]), []).extend(
                    (bars[p + i][0] + at * step, length * step * 0.92, note + lift, None if fall is None else fall + lift)
                    for at, length, note, fall in bar)
        for (block, under), events in lines.items():
            if under:  # the riff carries on beneath her chorus, thinner
                voices = [("panflute", 0, 0.45), ("pluck", 0, 0.45), ("pluck", -12, 0.3)]
            elif s.kind == "intro":
                voices = [("panflute", 0, 0.30)]
            else:
                voices = [("panflute", 0, 0.8), ("pluck", 0, 0.75), ("panflute", -12, 0.5), ("pluck", -12, 0.35)]
                if block or s is last:  # the third flute joins for the second half and for the last drop
                    voices.append(("panflute", 12, 0.3))
            for kind, octave, gain in voices:
                out += gain * glide_line([(t, d, m + octave, None if f is None else f + octave) for t, d, m, f in events], sr, n, kind)
            if palette.kit and s.kind == "drop":  # the song's own instrument plays along, plucked under the flutes
                for sound, up, gain in palette.kit.lead[:1]:
                    for t, d, m, _ in events:
                        x = 0.6 * 10 ** (gain / 20) * match_gain(sound, "softlead") * render_note(sound, sr, (440.0 * 2 ** ((m + up - 69) / 12),), d)
                        i = int(t * sr)
                        out[:, i : i + x.shape[1]] += x[:, : max(0, n - i)]
    return out


# One rhythm for lead, chords and crowd (palette.RHYTHMS). The classic is three-step hops that land back on the beat.
HOPS = (0, 3, 6, 9, 12, 14)


def anthem_line(phrase: list[list], key_root: int, mode: str, chords: list[Chord], hops: tuple[int, ...] = HOPS) -> list[list]:
    """The song's own chorus tune, made to jump to: her notes, on the drop's rhythm, so people know it
    already. Every second bar ends with a leap up; the fourth comes home on one long note.

    phrase: four bars of (step, steps long, midi). Returns four bars of the same.
    """
    sung = [(16 * i + at, note) for i, bar in enumerate(phrase) for at, _, note in bar]
    if not sung:
        return [[] for _ in phrase]
    home = key_root if mode == "major" else key_root + 3
    five = {(home + o) % 12 for o in (0, 2, 4, 7, 9)}
    middle = float(np.median([m for _, m in sung]))
    out = []
    for i, chord in enumerate(chords[: len(phrase)]):
        last = i % 4 == 3
        steps = hops[:-1] if last else hops
        bar = []
        for j, at in enumerate(steps):
            near = [m for t, m in sung if t <= 16 * i + at + 1]
            note = near[-1] if near else sung[0][1]
            while note - middle > 7:  # an octave slip in the pitch tracking would stick out
                note -= 12
            while middle - note > 7:
                note += 12
            tones = chord.at(at / 16).triad
            safe = {t for t in five if all((t - c) % 12 not in (1, 11) for c in tones)} | tones  # never a semitone off the chord
            allowed = tones if at in (0, 12) or last and j == len(steps) - 1 else safe
            note = min(range(int(note) - 6, int(note) + 7), key=lambda c: (c % 12 not in allowed, abs(c - note), c))
            if i % 2 == 1 and j >= len(steps) - 2 and not last:
                note = next(c for c in range(note + 3, note + 16) if c % 12 in tones)
            end = steps[j + 1] if j + 1 < len(steps) else 16
            bar.append((at, end - at, note))
        out.append(bar)
    return out


def locks(rhythm: str) -> bool:
    """Whether chords, tune and band all hit this one rhythm. Sparser ones leave the tune a rhythm of its own."""
    return sum(c != "." for c in rhythm) >= 4


def riff_line(phrase: list[list], key_root: int, mode: str, chords: list[Chord], hops: tuple[int, ...]) -> list[list]:
    """A hook, not a melody: one bar made of three of her notes, said three times over the changing chords, then a
    turn that climbs. In the pros' drops a bar's rhythm is the last one's again; a line that only follows her never sticks.
    """
    sung = [[(at, long, note) for at, long, note in bar] for bar in phrase]
    if not any(sung):
        return [[] for _ in phrase]
    source = max(sung[:2] if any(sung[:2]) else sung, key=len)
    middle = float(np.median([x[2] for bar in sung for x in bar]))
    fold = lambda m: m - 12 * round((m - middle) / 12)  # noqa: E731 - octave slips of the pitch tracking
    weight: dict[int, float] = {}
    for bar in sung:
        for _, long, m in bar:
            weight[int(round(fold(m)))] = weight.get(int(round(fold(m))), 0.0) + long
    three = sorted(weight, key=lambda m: -weight[m])[:3]
    raw = [min(three, key=lambda k: abs(k - fold(min(source, key=lambda x: abs(x[0] - at))[2]))) for at in hops]
    if len(set(raw)) == 1:  # she holds one note here: a hook needs a second one
        raw[len(raw) // 2] += 3
    home = key_root if mode == "major" else key_root + 3
    five = {(home + o) % 12 for o in (0, 2, 4, 7, 9)}
    out = []
    for i, chord in enumerate(chords[: len(phrase)]):
        put = lambda m, allowed: min(range(m - 6, m + 7), key=lambda c: (c % 12 not in allowed, abs(c - m), c))  # noqa: E731
        tones = [chord.at(at / 16).triad for at in hops]
        safe = [{t for t in five if all((t - c) % 12 not in (1, 11) for c in x)} | x for x in tones]
        bar = [put(m, tones[j] if at % 4 == 0 or j == 0 else safe[j]) for j, (at, m) in enumerate(zip(hops, raw))]
        if i % 4 == 3:  # the turn: two steps up, so that the next bar is wanted
            for j in range(max(1, len(bar) - 2), len(bar)):
                bar[j] = next(c for c in range(bar[j - 1] + 2, bar[j - 1] + 16) if c % 12 in tones[j])
        out.append([(at, (hops[j + 1] if j + 1 < len(hops) else 16) - at, m) for j, (at, m) in enumerate(zip(hops, bar))])
    return out


def anthem_melody(form: Form, melody: dict[int, list], a: Analysis, rhythm: str = ANTHEM, riff: bool = False) -> dict[int, list]:
    """The anthem for every bar of the drops, by position in the remix."""
    out: dict[int, list] = {}
    hops = tuple(i for i, c in enumerate(rhythm) if c != ".")
    for s in form.sections:
        for p in range(s.start, s.end - 3, 4) if s.kind == "drop" else ():
            chords = [a.chords[min(p + i, len(a.chords) - 1)] for i in range(4)] if a.chords else [Chord(a.key_root, "maj" if a.mode == "major" else "min")] * 4
            source = s.start if riff and any(melody.get(form.order[s.start] + i) for i in range(4)) else p  # one riff for the whole drop
            for i, bar in enumerate((riff_line if riff else anthem_line)([melody.get(form.order[source] + i, []) for i in range(4)], a.key_root, a.mode, chords, hops)):
                out[p + i] = bar
    return out


def play_hook(form: Form, melody: dict[int, list], a: Analysis, sr: int, n: int, style: str = "festival",
              palette: Palette = Palette(), genre: str = "") -> np.ndarray:
    """The drop's lead: the sung tune, on the style's sounds and in the style's rhythm, thicker after eight bars."""
    drop, riff = drop_of(genre, style), FLOWS.get(genre, Flow()).riff
    cast = palette.band(genre)
    lead = cast.lead if cast else drop.lead
    like = lead[0][0]
    if cast and not palette.front:  # one tune on one sound: three pros' drops have two or three notes sounding, not eight
        lead = lead[:1] + tuple((x, up, 0.6 * gain) for x, up, gain in drop.lead[:1] if x != lead[0][0])  # the style's own sound in unison: two that sound like one, bigger
    first, more, other = ([(x, up, gain * match_gain(x, "supersaw")) for x, up, gain in part] for part in (lead, () if cast else drop.more, cast.other[:1] if cast else ()))
    size = lambda part: sum(g * g / match_gain(x, "supersaw") ** 2 for x, _, g in part) ** 0.5  # noqa: E731 - how loud a group is
    dressed = lambda kit, db: [(x, up, first[0][2] * match_gain(x, like) * 10 ** ((gain + db) / 20)) for x, up, gain in kit.lead]  # noqa: E731
    join = []
    if palette.kit:
        own = dressed(palette.kit, 0 if palette.front else COLOUR)
        first = [(x, up, gain * (0.5 if x == like else 0.3)) for x, up, gain in first] + own if palette.front else first if cast else first + own
        join = [] if cast and not palette.front else dressed(palette.joins, -3 if palette.front else COLOUR - 2) if palette.joins else []
    bars = a.bars()
    out = np.zeros((2, n), dtype=np.float32)
    drops = [s for s in form.sections if s.kind == "drop"]
    together = cast is not None and locks(palette.rhythm)
    line = anthem_melody(form, melody, a, palette.rhythm if together else palette.riff or drop.riff or palette.rhythm, together)
    tune = lambda p: line.get(p, [])  # noqa: E731
    known = [x[2] for s in drops for p in range(s.start, s.end) for x in tune(p)]
    if not known:
        return out
    lift = 12 * int(np.round((76 - np.median(known)) / 12))  # sit where leads sit
    for s in drops:
        for p in range(s.start, s.end):
            step = (bars[p][-1] - bars[p][0]) / 16
            under = 0.75 if form.sung[p] else 1.0  # steps back when she sings
            under *= 1.25 if s is drops[-1] and len(drops) > 1 else 1.12 if p - s.start >= PHRASE else 1.0  # the tune itself grows, not only what is around it
            if not together and p - s.start < riff - 1 and drop.says[(p - s.start) % 4] == ".":  # the chords and the bass have the floor
                continue
            here = p - s.start
            block, last = here // PHRASE, s is drops[-1] and len(drops) > 1
            for at, length, note in tune(p):
                if cast and at >= 8 and room_for_answer(drop, here) and (not together or last and here >= PHRASE):
                    continue
                late = here >= PHRASE
                players = first
                if other and last and block >= 1:  # the second sound is what the last drop has more; the first one never leaves
                    players = first + [(x, up, 0.6 * gain) for x, up, gain in other]
                even = size(first) / size(players)
                voices = [(x, up, gain * even) for x, up, gain in players] + (join if s is drops[-1] else []) + (more if late or last else [])
                if (last and late) or (not cast and here >= PHRASE + 4):  # the tune an octave up as well: what makes the last one the big one
                    voices = voices + [(first[0][0], first[0][1] + 12, first[0][2] * (0.5 if last else 0.3))]
                if cast and last and block >= 2 and here % PHRASE >= PHRASE // 2 and a.chords:  # the second time round, somebody sings along a third or so above
                    tones = a.chords[min(p, len(a.chords) - 1)].at(at / 16).triad
                    above = next((k for k in range(3, 10) if (round(note) + k) % 12 in tones), 12)
                    voices = voices + [(players[0][0], players[0][1] + above, 0.55 * players[0][2] * even)]
                for sound, octave, gain in voices:
                    f = 440.0 * 2 ** ((note + lift + octave - 69) / 12)
                    x = render_note(sound, sr, (f,), step * max(0.4, length * drop.gate)) * gain * under
                    i = int((bars[p][0] + at * step) * sr)
                    k = min(x.shape[1], n - i)
                    if k > 0:
                        out[:, i : i + k] += x[:, :k]
    return out


# ---------------------------------------------------------------- the whole thing

BEAT_FIRST = (1.5, 3.5, -4.0, -2.0)  # dB on drums, bass, chords, tune: in FERDYN's drop the instruments are 9 dB under the whole, beat and bass 5
BAND_OVER = 5.0  # dB: how far everything else stands over the voice in a tropical drop she sings in (Kygo's Often: 8)
IN_THE_DROP = 5.5  # dB: she sings up against the beat (pros: the voice lies 9 to 10 dB under the whole, ours lay 13, then 12)
LOW_UNDER = {"intro": -8.0, "verse": -8.0, "lift": -5.0, "build": -5.0}  # dB: the bass before a drop, against the voice (pros: -4.5 in the bars leading up)
MUSIC_UNDER = {"intro": 4.0, "verse": 4.0, "lift": 3.0, "build": 2.5, "end": 3.5}  # the same for everything above it (pros: about -4.5, and as loud as the bass)
OWN_DROP = 11.5  # dB against the singer's level: the synths and the chant of a song's own drop
CROWD_UP = 3.0  # dB: its chant against its synths, compared with the record
FLOOR_ALONE = 3.5  # dB: how much louder a riff is when nobody sings (14 drops with a singer against 9 without: -10.5 and -7)
BASS_DUCK, BASS_BACK = 0.75, 0.45  # how far a held bass steps back for the kick, and for how many beats: theirs falls 6 dB inside a beat, ours fell 27
BITE = (-3.0, -4.0)  # dB: a drop's music at 1 to 4 kHz against all of it above 150 Hz, under a singer and without one (as measured)
WORDS_OVER = 0.0  # dB: how far the voice stands above everything else at 1-4 kHz, where words are understood


def _clear_the_words(buses: dict, vocal: np.ndarray, rest: np.ndarray, busy: np.ndarray, form: Form, sections: list[Section],
                     bars: list[np.ndarray], sr: int, n: int) -> None:
    """In the sung bars of a drop the instruments step back between 900 Hz and 6 kHz by just as much as each bar
    needs, and only while she sings. Changes `buses` in place."""
    middle = lambda x: fx.lowpass(fx.highpass(x, sr, 1000, order=2), sr, 4000, order=2)  # noqa: E731
    mine = [r for r in ("music", "hook") if r in buses]
    sung = [b for s in sections if s.kind == "drop" for b in range(s.start, s.end) if b < len(form.sung) and form.sung[b]]
    if not mine or not sung:
        return
    v, tune, other = (middle(x) for x in (vocal, sum(buses[r] for r in mine), rest + sum(b for r, b in buses.items() if r not in mine)))
    cut = np.zeros(len(bars))
    power = lambda x, i: float(np.mean(x[:, i] ** 2))  # noqa: E731
    for b in sung:
        i = slice(int(bars[b][0] * sr), int(bars[b][-1] * sr))
        said, played = power(v, i), power(tune, i)
        room = max(said / 10 ** (WORDS_OVER / 10) - power(other, i), said / 10 ** 0.4)  # what the drums leave; where they leave nothing, that is not the riff's to pay for
        if said > 1e-9 and played > max(room, 0):
            cut[b] = min(8.0, 10 * np.log10(played / max(room, played / 10 ** 0.8)))
    cut[sung] = np.convolve(np.pad(cut[sung], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")  # nobody should hear a knob turned
    dip = 1 - _bar_curve(10 ** (-cut / 20), bars, sr, n, 1.0, ramp=0.05)
    dip = dip * (0.4 + 0.6 * _curve(busy, sr, n))
    for r in mine:
        buses[r] = buses[r] - fx.lowpass(fx.highpass(buses[r], sr, 900, order=1), sr, 6000, order=1) * dip


# How loud a dance remix is from section to section, dB under its drop: (first bar, last bar). The typical moment of the
# sets and remixes measured lies 2 to 3 dB under their loudest, 5 at most; ours lay 5 to 6 under, with leaps of 14.
PATH = {"intro": (-8.5, -7.0), "verse": (-7.0, -5.5), "lift": (-5.0, -4.0), "build": (-3.5, -2.0), "drop": (-0.5, 0.0), "end": (-6.0, -7.0), "dj": (-6.0, -4.0)}
PARTY_PATH = {**PATH, "intro": (-6.0, -5.2), "verse": (-4.8, -4.3), "lift": (-3.4, -3.1), "build": (-2.9, -2.6), "end": (-5.0, -6.0)}  # nearly all of a big drop is deep bass; the build must not beat it on small speakers
TROPICAL_PATH = {**PATH, "lift": (-5.5, -5.5), "build": (-5.5, -5.0), "end": (-5.5, -7.0)}
BREATH = -5.0  # the bar before the drop


def loudness_of_bars(x: np.ndarray, sr: int, bars: list[np.ndarray]) -> np.ndarray:
    """dB per bar, weighted the way ears are: bass counts for less, the top for more."""
    y = fx.highpass(x, sr, 60, order=1)
    y = y + 0.58 * fx.highpass(y, sr, 1500, order=1)
    return np.array([_db(y[:, int(b[0] * sr) : int(b[-1] * sr)]) if int(b[-1] * sr) > int(b[0] * sr) and int(b[0] * sr) < y.shape[1] else -120.0 for b in bars])


def _flow(mix: np.ndarray, sections: list[Section], bars: list[np.ndarray], sr: int, path: dict[str, tuple[float, float]]) -> np.ndarray:
    """Hold every bar to one smooth line of loudness, voice and band together, so nothing leaps or falls into a hole."""
    now = loudness_of_bars(mix, sr, bars)
    drops = [b for s in sections if s.kind == "drop" for b in range(s.start, s.end)]
    if not drops:
        return mix
    top = float(np.percentile(now[drops], 70))
    move = np.zeros(len(bars))
    for i, s in enumerate(sections):
        if s.kind == "ring":
            move[s.start : s.end] = move[s.start - 1] if s.start else 0.0
            continue
        first, last = path[s.kind]
        if s.kind == "intro" and i:  # after a drop: down to earth, not off a cliff
            first, last = -5.0, -6.5
        line = np.linspace(first, last, s.end - s.start)
        if s.kind == "build":
            line[-1] = BREATH
        if s.kind == "drop":  # half a step back before every new eight bars, so that they land
            line[PHRASE - 1 : -1 : PHRASE] -= 3.0
        here = now[s.start : s.end]
        need = top + line - here
        typical = float(np.median(need))
        need = np.minimum(need, typical + 7)  # an almost silent bar is not blown up into a noisy one
        if s.kind == "drop":  # a drop's own hits and gaps are its shape
            need = np.clip(need, -3.5, 3.5)
        else:
            need[here < top - 45] = typical
        eased = np.convolve(np.pad(need, 1, mode="edge"), [0.15, 0.7, 0.15], "valid")
        eased = np.minimum(eased, np.maximum(need, eased - 6))  # what sticks out is turned down in full
        if s.kind == "build":
            eased[-1] = need[-1]
        if s.kind == "drop":  # the ones are not to give any of it back
            eased = need
        move[s.start : s.end] = np.clip(eased, -12, 14)
    if sections[-1].end < len(bars):
        move[sections[-1].end :] = move[sections[-1].end - 1]
    return mix * _bar_curve(10 ** (move / 20), bars, sr, mix.shape[1], 1.0, ramp=0.12)


def _chopped(parts: list[Layer], inside: set[int], bars: list[np.ndarray], sr: int, n: int, gain: float, floor: float) -> np.ndarray:
    """A volume curve that opens on the hits of the drop's stab and nearly closes between them; 1 outside the drop."""
    curve = np.ones(n, dtype=np.float32)
    hits = {b: [i for i, c in enumerate(l.pattern) if c in "xX"] for l in parts if l.name in ("drop stab", "drop stab, answering", "drop stab, stepping out") for b in l.bars or []}
    for b in sorted(inside):
        t = np.array(bars[b][:5]) * sr
        at = lambda step: np.interp(step / 4, np.arange(5), t)  # noqa: E731
        shape = np.full(max(0, min(n, int(t[4])) - int(t[0])), 1.0 if b not in hits else floor, dtype=np.float32)
        for step, nxt in zip(hits.get(b, []), [*hits.get(b, [])[1:], 16]):
            shape[int(at(step) - t[0]) : int(at(min(nxt - 0.25, step + 2)) - t[0])] = 1.0
        curve[int(t[0]) : int(t[0]) + len(shape)] = gain * shape
    return uniform_filter1d(curve, max(1, int(0.006 * sr)))  # no clicks


def _ring_out(mix: np.ndarray, i: int, j: int) -> None:
    """Fade to silence between samples i and j, in place. The audio may stop a little before j."""
    j = min(j, mix.shape[1])
    if j > i:
        mix[:, i:j] *= np.cos(np.linspace(0, np.pi / 2, j - i)) ** 2
        mix[:, j:] = 0


def build(stems: dict[str, np.ndarray], sr: int, a: Analysis, g: Genre, extra: list[Layer], *, rate: float, beat_mult: float,
          semitones: float = 0.0, gains: dict[str, float] | None = None, intensity: float = 1.0, builds: bool = False,
          intro: int = 0, outro: int = 0, voice=None, overlay: bool = False,
          closeness: float = 0.75, timing: float = 0.85, fixed: frozenset = frozenset(), palette: Palette | None = None,
          title: str = "", words=None, chorus: list[float] = (), found_at: list[float] | None = None, say=lambda m: None, notes: list[str] | None = None) -> tuple[np.ndarray, Analysis, list[Section]]:
    """Returns (mix before mastering, analysis of the result, its sections). `voice` re-voices the vocal stem.

    overlay: no genre, just added parts - the original stays whole underneath.
    fixed: stems whose level the user set by hand; the arrangement leaves those alone.
    title: the song's name, if known. Choruses tend to sing it.
    words: gives what is sung and when, in the time of `stems` (stems.words_of), if the chorus must be found.
    chorus: where the user says choruses start, in the time of `stems`. found_at: gets the starts that were used.
    """
    notes = notes if notes is not None else []
    gains = {"vocals": 1.0, "drums": 1.0, "bass": 1.0, "other": 1.0, **(gains or {})}
    electronic = g.category in ("Electronic", "Hip-hop & R&B", "Latin & global") or g.builds
    k = min(1.0, intensity)

    before = a.beats
    stems, a = warp_stems(stems, sr, a, rate, semitones, say)
    after = a.beats[: len(before)]
    if beat_mult != 1.0:
        a = retime(a, 1.0, 0, beat_mult)
    untouched = stems["vocals"]
    if timing > 0 and not overlay and gains["vocals"] > 0 and any(role(l.sound) == "drums" for l in g.layers):
        # a steady dance beat asks for tighter singing than a band, and a swung one has no straight grid
        ease = (1.0 if g.category == "Electronic" else 0.6) * (0.5 if g.swing > 0.05 or g.shuffle else 1.0)
        stems["vocals"], moved = tighten(stems["vocals"], sr, a.beats, min(1.0, timing) * ease)
        if moved:
            say("nudging the singer's words onto the beat")
            notes.append(f"vocal timing: words moved {1000 * moved:.0f} ms on average to sit on the beat")
    sections, first_sung, n_bars = plan_sections(stems, sr, a, electronic)
    if voice is not None and gains["vocals"] > 0:
        stems["vocals"] = fit_length(voice(stems["vocals"], a), stems["vocals"].shape[1])
    loud_bars = sum(x.end - x.start for x in sections if x.level == 3)
    club = g.category == "Electronic" and not overlay and gains["vocals"] > 0 and n_bars >= 32 and 8 <= loud_bars \
        and _db(stems["vocals"]) > _db(stems["other"]) - 15
    form, melody, plan, chants = None, {}, "", []
    if intro or outro or club:
        hooks = {}
        if club:
            when = lambda t: float(np.interp(t, before, after))  # noqa: E731 - from the song's time to the remix's
            heard = words() if words else []
            hook = lyrics.hook([(when(p), when(q), w) for p, q, w in heard], a.bars()[:n_bars], title)
            begin = np.array([b[0] for b in a.bars()[:n_bars]])
            told = [int(np.argmin(np.abs(begin - when(t)))) for t in chorus]
            found = find_choruses(stems, sr, a, n_bars, first_sung, sections, hook, told)
            if len(found) == 2 or (told and found):
                sections = mark_choruses(sections, found)
                if found_at is not None:
                    found_at += [float(np.interp(begin[p], after, before)) for p, _ in found]
            chants = find_chants(stems["vocals"], sr, a.bars()[:n_bars], [(when(p), when(q), w) for p, q, w in heard],
                                 stems["other"] + stems["bass"] + stems["drums"]) if g.form != "tropical" else []
            if g.form != "tropical":
                plan = choose_plan(FLOWS.get(g.name, Flow()), chants, palette.main if palette else None)
                notes.append(f"plan: {PLANS[plan]}")
            say("finding the tune for the drop in the singer's own melody")
            hooks, melody = find_hooks(stems["vocals"], sr, a, sections)
        if intro or outro:
            say("building the DJ intro and outro from the song's own music")
        loud = _bar_db(stems["vocals"], sr, a.bars())
        words = np.where(loud > max(np.percentile(loud, 85) - 12, -45))[0]
        lines, beat = sung_lines(stems["vocals"], sr), 60 / a.bpm
        clean = {i for i, b in enumerate(a.bars()) if not any(p < b[0] - beat and q > b[0] + 0.1 for p, q in lines)}
        form = make_form(sections, first_sung, n_bars, intro, outro, club, 16, hooks,
                         int(words[-1]) if len(words) else None, len(a.bars()), g.form, clean, set(words.tolist()), FLOWS.get(g.name, Flow()), slow=g.form == "tropical" and a.bpm < 90,
                         plan=plan, chants=chants)
        if chants:
            stems["crowd"] = untouched
        under, looped = hold_loop(form, a.chords, melody) if club and g.name in PARTY and plan != "own drop" else (None, {})
        stems, a = _resequence(stems, sr, a, form.order, [yes and i not in form.own for i, yes in enumerate(form.sung)], under)
        if looped:
            a = replace(a, chords=[looped.get(b, c) for b, c in enumerate(a.chords)])
            notes.append("one loop under the whole drop: " + " ".join(looped[b].name for b in sorted(looped)[:4]))
        crowd = stems.pop("crowd", None)
        sections = form.sections
    palette = palette or Palette()
    if club:
        choices = RHYTHMS if g.form == "tropical" else drop_of(g.name, g.form).rhythms
        sung = [melody[b] for s in sections if s.kind == "drop" for b in form.order[s.start : s.end] if b in melody]
        drop = drop_of(g.name, g.form)
        band = (stems["drums"] + stems["other"] + stems["bass"]).mean(axis=0)
        held = [min(x[1], 8) for bar in sung for x in bar]
        song = Song(palette.heard, float(np.clip(np.mean(held) / 6, 0, 1)) if held else 0.5, brightness(stems["other"].mean(axis=0), sr), groove_of(band, sr, a.bars()))
        palette = replace(palette, rhythm=pick_rhythm(sung, choices, song.groove) if palette.voiced else choices[0])
        if palette.voiced and drop.riff and g.form != "tropical":
            palette = replace(palette, riff=pick_rhythm(sung, (drop.riff, *(r for r in (*drop.rhythms, palette.rhythm) if sum(c != "." for c in r) >= 4)), song.groove))
        number = int.from_bytes(hashlib.sha256(f"{title or ''} {a.key_root} {a.mode}".encode()).digest()[:4], "big")
        if palette.voiced and g.name in RIFFS:
            palette = replace(palette, riff=pick_rhythm(sung, RIFFS[g.name], song.groove, number + palette.take))
        palette = replace(palette, cast=pick(g.name, palette.main, palette.second, number, palette.take, song if palette.heard else None) if palette.voiced else palette.take)
        if palette.voiced and not palette.front and cast_of(g.name, palette.cast):
            home = {drop.body[0], drop.last[0], *(x[0] for x in (*drop.lead, *drop.more))}
            made, guest = tailor(cast_of(g.name, palette.cast), song, g.name, home, palette.rhythm)
            palette = replace(palette, made=made, guest=guest)
        if palette.band(g.name):
            look = PARTY.get(g.name)
            stab = look and (palette.kit.chords if palette.front and palette.kit else look.stabs[palette.cast % len(look.stabs)])[0]
            notes.append(f"drop line-up: {f'the beat, one bass, a {CALLED.get(stab, stab)} riff and the singer' if look else palette.band(g.name).name}")
        if palette.kit and (palette.front or g.name not in PARTY):
            notes.append(f"the drop {'plays' if palette.front else 'is coloured with'} this song's own instruments: {palette.describe()}")
        fresh = []
        if a.chords and g.form != "tropical" and plan != "own drop":  # a drop of its own has its chords already, and the chorus after it too; Kygo's piano plays the song's own chords all the way through
            chords = [a.chords[min(b, len(a.chords) - 1)] for b in range(len(a.bars()))]
            tune = [melody.get(o, []) if yes else [] for o, yes in zip(form.order, form.sung)]
            style, spans = drop_of(g.name, g.form), [range(s.start, s.end) for s in sections if s.kind == "drop"]
            every = [b for x in spans for b in x] if all(len(x) % PHRASE == 0 for x in spans) else []
            if every:  # one song, one set of chords: judged on what is sung in all its drops
                got, new = drop_chords([chords[b] for b in every], [tune[b] for b in every], style, a.key_root, a.mode)
                fresh += [new]
                for b, c in zip(every, got) if new else ():
                    chords[b] = c
            if not any(fresh):
                for x in spans:
                    chords[x.start : x.stop] = drop_chords(chords[x.start : x.stop], tune[x.start : x.stop], replace(style, loops=()), a.key_root, a.mode)[0]
            a = replace(a, chords=chords)
        if any(fresh):
            first = next(s for s in sections if s.kind == "drop")
            notes.append("new chords in the drop, in the song's key: " + " ".join(c.name for c in a.chords[first.start : first.start + 8]))
    a = replace(a, chords=look_ahead(a.chords))
    bars = a.bars()
    n = stems["vocals"].shape[1]
    level = np.zeros(len(bars), dtype=int)
    for s in sections:
        level[s.start : s.end] = s.level
    notes.append("arrangement: " + describe(sections, a))

    # ---- new parts, one bus per role
    base = list(g.layers)
    everything = base + list(extra)
    extra_ids = set(range(len(base), len(everything)))
    in_drop = [b for s in sections if s.kind == "drop" for b in range(s.start, s.end)]
    alone = frozenset(b for b in in_drop if club and not form.sung[b])  # nobody sings: the riff has the floor
    chanted = sorted(form.own) if club else []
    line = number if club else 0
    if club and palette.riff and palette.riff in RIFFS.get(g.name, ()) and a.chords:
        place = {b: b - s.start for s in sections if s.kind == "drop" for b in range(s.start, s.end) if b < len(a.chords) and form.sung[b] and b not in form.own}
        line = ()
        for k, pat in enumerate((palette.riff, palette.riff, turned(palette.riff)) * 2):  # a bar, the next one, the answer; and three others from the ninth bar on
            mine = [b for b, at in place.items() if (at % 4 == 3) == (k % 3 == 2) and (k % 3 == 2 or at % 2 == k % 3) and (at % (2 * PHRASE) >= PHRASE) == (k >= 3)]
            mine = mine or [b for b, at in place.items() if (at % 4 == 3) == (k % 3 == 2)]
            line += (top_line(pat, [a.chords[b] for b in mine], [melody.get(form.order[b], []) for b in mine], number, (line[k - 3],) if k >= 3 else line[-1:]),)
        notes.append("the drop plays " + palette.riff + ", top notes " + " ".join(line))
    parts = _club_parts(base, sections, list(extra), g.form, palette, g.name, line, alone, frozenset(chanted)) if club else arrange(everything, sections, electronic, builds, extra_ids)
    if overlay and (intro or outro) and not any(role(l.sound) == "drums" for l in everything):
        edge = [b for s in sections for b in range(s.start, s.end) if b < intro or b >= sections[-1].end - outro]
        parts += [replace(l, bars=edge) for l in DJ_KIT]
    if parts:
        say(f"playing {len(parts)} parts on the song's beat and chords: " + ", ".join(dict.fromkeys(l.name for l in parts)))
    buses, kicks = {}, np.array([])
    for r in ("drums", "bass", "music"):
        mine = [l for l in parts if (role(l.sound) if l.sound not in ("riser", "uplifter", "impact") else "fx") == r]
        if mine:
            buses[r], hits = render_layers(mine, a, sr, n, swing=g.swing, shuffle=g.shuffle, humanize=0.5 * g.humanize)
            if r == "drums":
                kicks = np.sort(np.concatenate([hits.get(l.name, np.array([])) for l in mine if l.sound in KICKS] or [np.array([])]))
    floor = None
    if club and g.form != "tropical":  # a bass for the bars whose own one is missing; how much of it is decided below
        held = [b for s in sections if s.kind in ("intro", "verse") and any(form.sung[s.start : s.end]) for b in range(s.start, s.end)]
        moving = [b for s in sections if s.kind in ("lift", "build") for b in range(s.start, s.end)]
        busy_low = {b for l in parts if role(l.sound) == "bass" for b in l.bars or []}
        floor = render_layers([Layer("sub", HOLD, notes="R", octave=1, length=15.5, bars=[b for b in held if b not in busy_low], follow_energy=False, name="held bass"),
                               Layer("bass", STEADY, notes="R", octave=1, length=1.7, bars=[b for b in moving if b not in busy_low], follow_energy=False, name="moving bass")], a, sr, n)[0]
    fxl = [l for l in parts if l.sound in ("riser", "uplifter", "impact")]
    effects = render_layers(fxl, a, sr, n)[0] if fxl else None
    hook = None  # in a party drop the riff is new, as in every professional one measured; other styles quote the sung tune
    if club and g.name not in PARTY:
        hook = play_tropical(form, melody, a, sr, n, palette) if g.form == "tropical" else play_hook(form, melody, a, sr, n, g.form, palette, g.name)
    if hook is not None and not hook.any():
        hook = None
    big = club and g.form != "tropical"
    drop = drop_of(g.name, g.form)
    new_drums = "drums" in buses
    new_bass = "bass" in buses or any(l.sound == "kick808" for l in everything)

    # ---- the original, thinned out as the new parts take over
    keep = np.array(KEEP_ELECTRONIC if electronic else KEEP_BAND)
    lv = level.astype(int)
    drum_need = 1 if new_drums else 9
    bass_need = 2 if electronic else 1
    g_other = 1 + k * (keep[lv] * (g.original_music if g.original_music < 1 else 1.0) ** (lv > 0) - 1)
    g_drums = np.where(lv >= drum_need, 1 - k, 1.0 if new_drums else 1 + k * (g.original_drums - 1))
    g_bass = np.where((lv >= bass_need) & new_bass, 1 - k, 1.0)
    if club:  # synths take over from the band: it returns for breakdowns, and is a memory in the drop
        role_of = {"intro": 0.9, "verse": 0.7, "lift": 0.35, "build": 0.25, "drop": 0.08, "end": 0.7, "ring": 0.7, "dj": 0.4}
        if g.form != "tropical":  # what comes before a professional drop is as full as the song: the band stays, and the style plays along
            share = SCENES[g.name].band if g.name in SCENES else 0.7
            role_of.update(verse=0.5 + 0.4 * share, lift=0.5 + 0.2 * share, build=0.4, intro=0.6 + 0.4 * share, end=0.6 + 0.4 * share)
        if g.name in PARTY:
            role_of["drop"] = 1.0  # levelled and chopped below
        if any(fresh):  # the band plays the old chords
            role_of["drop"] = 0.0
        if g.form == "tropical":  # piano and strings are the band now
            role_of = {"intro": 0.0, "verse": 0.3, "lift": 0.15, "build": 0.1, "drop": 0.0, "end": 0.4, "ring": 0.4, "dj": 0.2}
        want = np.array([role_of[s.kind] for s in sections for _ in range(s.start, s.end)])
        want = np.concatenate([want, np.ones(max(0, len(bars) - len(want)))])
        g_drums, g_bass = np.full(len(bars), 1 - k), np.full(len(bars), 1 - k)
        g_bass[[b for s in sections if s.kind == "intro" for b in range(s.start, s.end)]] = 1 - k if g.form == "tropical" else 1.0
        if g.form != "tropical":  # and so does its bass, until the last two bars before the drop
            own = [b for s in sections if s.kind in ("verse", "lift", "build", "end") for b in range(s.start, s.end)]
            busy_low = {b for l in parts if role(l.sound) == "bass" for b in l.bars or []}
            g_bass[[b for b in own if b not in busy_low]] = 1.0
        want[chanted] = 0.0
        g_bass[chanted] = 0.0
        g_other = 1 + k * (want - 1)
    if overlay:
        g_other, g_drums, g_bass = (np.ones(len(bars)) for _ in range(3))
        new_bass = False
    if "drums" in fixed:
        g_drums = np.ones(len(bars))
    if "bass" in fixed:
        g_bass, new_bass = np.ones(len(bars)), False
    if "other" in fixed:
        g_other = np.ones(len(bars))
    other = stems["other"]
    thin = fx.highpass(other, sr, 180, order=2)  # leave the low end to the new bass
    taken = (lv >= bass_need) & new_bass
    if club and g.form != "tropical":
        taken = np.isin(np.arange(len(bars)), [b for l in parts if role(l.sound) == "bass" for b in l.bars or []])
    w = _bar_curve(taken.astype(float) * k, bars, sr, n, 0.0)
    other = other * (1 - w) + thin * w
    other = other * _bar_curve(g_other, bars, sr, n, 1.0) * gains["other"]
    drums0 = stems["drums"] * _bar_curve(g_drums, bars, sr, n, 1.0) * gains["drums"]
    bass0 = stems["bass"] * _bar_curve(g_bass, bars, sr, n, 1.0) * gains["bass"]
    if builds or club:  # the music thins out into each drop
        for s in (s for s in sections if s.build):
            i0, i1 = int(bars[s.end - 2][0] * sr), int(bars[s.end - 1][-1] * sr)
            rising = np.linspace(0, 1, i1 - i0)
            for buf in (other, bass0, buses.get("music"), floor):
                if buf is not None:
                    ramp = rising ** (1.5 if buf is not bass0 and buf is not floor else 0.5)  # the bass goes first: in 101 drops it is 17 dB down in these two bars
                    seg = buf[:, i0:i1]
                    buf[:, i0:i1] = seg * (1 - ramp) + fx.highpass(seg, sr, 700, order=2) * ramp

    # ---- balance against the vocal
    vocal = _level_vocal(stems["vocals"], sr)
    vb = _bar_db(vocal, sr, bars)
    active = [i for i in range(len(bars)) if vb[i] > np.percentile(vb, 90) - 9]
    orig_db = _loud_db(stems["other"] + stems["drums"] + stems["bass"], sr, bars, list(np.where(level >= 2)[0])) or -20.0
    v_db = _loud_db(vocal, sr, bars, active) or -120.0
    has_vocal = v_db > orig_db - 18
    ref = max(v_db, orig_db - 4) if has_vocal else orig_db
    vocal = vocal * (10 ** ((ref - v_db) / 20) if has_vocal else 1.0)
    target = dict(zip(("drums", "bass", "music"), BALANCE.get(g.category, (-4.0, -6.0, -7.0))))
    if big:  # the kick is the loudest thing in the room (measured); what comes next is the style's choice
        target.update(zip(("drums", "bass", "music"), PARTY[g.name].loud if g.name in PARTY else np.add(drop.loud[:3], BEAT_FIRST[:3])))
    if club and g.name in PARTY and "bass" in buses:  # a growl on top of the bass: a phone cannot play the note, but it can play this
        x = buses["bass"] / (np.percentile(np.abs(buses["bass"]), 99) + 1e-9)
        clear = {"partybass", "sub", "organbass", "donk"}
        clean = any(l.name.startswith("drop bass") and l.sound in clear for l in parts) and [replace(l, sound="snarl") for l in parts if l.sound in clear | {"bass"}]
        if clean:  # from the notes themselves: distortion adds major thirds, which clashed with every minor chord and with the singer
            growl = render_layers(clean, a, sr, n, swing=g.swing, shuffle=g.shuffle)[0]
        else:  # a wobble or a reese is meant to be dirty
            growl = fx.lowpass(fx.highpass(np.tanh(5 * x), sr, 220, order=2), sr, 2200, order=1)
        buses["bass"] = buses["bass"] + growl * (PARTY[g.name].growl * _db_ratio(buses["bass"], growl))
    if big:
        for r in buses:
            if r == "music":  # the kick and bass own the bottom; the chords keep their body
                here = _bar_curve(np.isin(np.arange(len(bars)), [b for s in sections if s.kind == "drop" for b in range(s.start, s.end)]).astype(float), bars, sr, n, 0.0, ramp=0.01)
                lean = fx.eq(fx.highpass(buses[r], sr, 130, order=2), sr, mid_db=4, mid_freq=380, high_db=3, high_freq=4500)
                if palette.kit:
                    lean = fx.eq(lean, sr, high_db=1.5, high_freq=8000)
                buses[r] = buses[r] * (1 - here) + lean * here
    loud = list(np.where(level == 3)[0])
    for r, buf in buses.items():
        now, under = _loud_db(buf, sr, bars, loud), 0.0
        if now is None:  # nothing to go by in the drop: hardstyle's kick is its bass, and the build's must not outdo it
            now, under = _loud_db(buf, sr, bars, list(range(len(bars)))), -8.0 if club else 0.0
        if r == "drums":
            under -= _seasoning(parts)
        if now is not None:
            buses[r] = buf * 10 ** ((ref + target[r] + under + g.instruments_db + 20 * np.log10(max(intensity, 0.05)) - now) / 20)
    if big and "music" in buses and g.name in PARTY:  # dark under a singer, bright and louder without
        free = _bar_curve(np.isin(np.arange(len(bars)), sorted(alone)).astype(float), bars, sr, n, 0.0, ramp=0.01)
        there = _bar_curve(np.isin(np.arange(len(bars)), in_drop).astype(float), bars, sr, n, 0.0, ramp=0.01)
        now = np.concatenate([buses["music"][:, int(bars[b][0] * sr) : int(bars[b][-1] * sr)] for b in in_drop], axis=1)
        share = _db(fx.lowpass(fx.highpass(now, sr, 1000, order=4), sr, 4000, order=4)) - _db(fx.highpass(now, sr, 150, order=4))
        dark, bright = (fx.eq(buses["music"], sr, mid_db=3.0, mid_freq=1400, high_db=float(np.clip(x - share, -6, 8)), high_freq=1500) for x in BITE)  # a saw needs none of it, a banjo less than it has
        buses["music"] = buses["music"] * (1 - there) + dark * (there - free) + bright * 10 ** (FLOOR_ALONE / 20) * free
        vocal = vocal * (1 - there) + fx.eq(vocal, sr, high_db=-3.5, high_freq=2600) * 10 ** (IN_THE_DROP / 20) * there
    if effects is not None:
        if big and len(kicks):  # a boom under the first kick of a drop took 0.7 dB from it: the two waves work against each other
            effects = fx.highpass(effects, sr, 130, order=2)
        effects = effects * 10 ** ((ref - 7 - _db(effects[:, np.abs(effects).max(axis=0) > 1e-3])) / 20)

    if hook is not None:
        now = _loud_db(hook, sr, bars, [b for s in sections if s.kind == "drop" for b in range(s.start, s.end)])
        if now is not None:
            hook = hook * 10 ** ((ref + (drop.loud[3] + BEAT_FIRST[3] if big else 1.0) + 20 * np.log10(max(k, 0.05)) - now) / 20)
            if big:  # bright, and no wider than a club system in mono can take
                hook = fx.stereo_width(fx.eq(hook, sr, high_db=4, high_freq=4500), 0.9)
                if palette.kit:  # real instruments have less air on top than saws; the drop needs it back
                    hook = fx.eq(hook, sr, high_db=2, high_freq=8000)
            hook = fx.delay(fx.reverb(hook, sr, size=1.6, mix=0.18), sr, 45.0 / a.bpm, feedback=0.3, mix=0.2)

    # ---- space and movement
    if "music" in buses:
        m = fx.reverb(buses["music"], sr, size=1.8, mix=min(0.4, 0.1 + g.reverb * k))
        if g.delay:
            m = fx.delay(m, sr, 45.0 / a.bpm, mix=min(0.4, g.delay * k))
        if club and g.name in PARTY:  # the stabs of a drop are dry: the gap after a hit is what you move to
            here = _bar_curve(np.isin(np.arange(len(bars)), [b for s in sections if s.kind == "drop" for b in range(s.start, s.end)]).astype(float), bars, sr, n, 0.0, ramp=0.01)
            m = m * (1 - here) + fx.reverb(buses["music"], sr, size=0.6, mix=0.07) * here
        buses["music"] = m
    vocal = vocal * 10 ** (1.5 / 20)
    if has_vocal and gains["vocals"] > 0:  # everything tonal makes room for the words, only while they last
        e = _follow(vocal, sr, 0.2)
        busy = np.clip(e / (0.5 * np.percentile(e, 80) + 1e-9), 0, 1)
        dip = _curve(busy, sr, n) * (1 - 10 ** (-4.5 / 20))
        for name, buf in [("other", other), *((r, b) for r, b in buses.items() if r == "music")]:
            words = fx.lowpass(fx.highpass(buf, sr, 900, order=1), sr, 6000, order=1)
            buf -= words * dip
    if big and has_vocal:  # chords and guitars stand nearly as tall as she does before a drop, not somewhere behind the bass
        body = lambda x, i: fx.highpass(x[:, i], sr, 150, order=2)  # noqa: E731
        more = np.ones(len(bars))
        for s in sections:
            for p in range(s.start, s.end, 4) if s.kind in MUSIC_UNDER and any(form.sung[s.start : s.end]) else ():
                q = min(p + 4, s.end)
                i = slice(int(bars[p][0] * sr), int(bars[q - 1][-1] * sr))
                now = _db(body(other, i) + (body(buses["music"], i) if "music" in buses else 0.0))
                more[p:q] = 10 ** (np.clip(ref - MUSIC_UNDER[s.kind] - now, -3, 12) / 20) if now > -90 else 1.0
        more = _bar_curve(more, bars, sr, n, 1.0, ramp=0.1)
        other = other * more
        if "music" in buses:
            buses["music"] = buses["music"] * more
    if floor is not None:  # the song's own bass is the bass; where it is missing, ours makes up the difference
        deep = lambda x: fx.lowpass(x, sr, 150, order=2)  # noqa: E731
        mine, want, cut = deep(other + bass0), np.zeros(len(bars)), np.ones(len(bars))
        for s in sections:
            if s.kind in LOW_UNDER and any(form.sung[s.start : s.end]):
                for p in range(s.start, s.end, 4):
                    q = min(p + 4, s.end)
                    i = slice(int(bars[p][0] * sr), int(bars[q - 1][-1] * sr))
                    goal, have, own = ref + LOW_UNDER[s.kind], _db(mine[:, i]), _db(floor[:, i])
                    if have > goal + 2:  # a loud bass would be all there is once the verse is filled up to the voice
                        cut[p:q] = 10 ** ((goal + 2 - have) / 20)
                    elif have < goal - 1.5 and own > -90:
                        want[p:q] = 10 ** ((10 * np.log10(10 ** (goal / 10) - 10 ** (have / 10)) - own) / 20)
        bass0 = bass0 * _bar_curve(cut, bars, sr, n, 1.0, ramp=0.1) + floor * _bar_curve(want, bars, sr, n, 0.0)
    if club and g.name in PARTY and in_drop and not any(fresh):  # her own band plays the riff with the synths: what a drop shares with its song
        open_ = [b for b in in_drop if b not in chanted]
        have = _loud_db(fx.highpass(other, sr, 180, order=2), sr, bars, open_) if open_ else None
        if have is not None and have > ref - 45:
            inside = _bar_curve(np.isin(np.arange(len(bars)), open_).astype(float), bars, sr, n, 0.0, ramp=0.01)
            now = np.concatenate([other[:, int(bars[b][0] * sr) : int(bars[b][-1] * sr)] for b in open_], axis=1)
            share = _db(fx.lowpass(fx.highpass(now, sr, 1000, order=4), sr, 4000, order=4)) - _db(fx.highpass(now, sr, 150, order=4))
            clear = fx.eq(fx.highpass(other, sr, 150, order=4), sr, high_db=float(np.clip(BITE[0] - share, 0, 6)), high_freq=1200)  # the kick and the bass own the bottom; the riff bites
            other = other * (1 - inside) + clear * inside
            other = other * _chopped(parts, set(open_), bars, sr, n, 10 ** (np.clip(ref + target["music"] + PARTY[g.name].band - have, -12, 20) / 20), PARTY[g.name].chop)
    own = None
    if chanted and big:  # the song's own drop, as recorded: chant, synths and bass were made for each other and stay together to the sample
        here = _bar_curve(np.isin(np.arange(len(bars)), chanted).astype(float), bars, sr, n, 0.0, ramp=0.005)
        i = np.concatenate([np.arange(int(bars[b][0] * sr), int(bars[b][-1] * sr)) for b in chanted])
        tune = fx.highpass(stems["other"] + crowd * 10 ** (CROWD_UP / 20), sr, 110, order=2) * here
        tune = fx.eq(tune, sr, high_db=2.5, high_freq=900)
        deep = stems["bass"] * here
        own = tune * 10 ** ((ref + OWN_DROP - _db(tune[:, i])) / 20) + deep * 10 ** ((ref + target["bass"] - _db(deep[:, i])) / 20)
    band = other + bass0
    if g.sidechain and len(kicks):
        depth = min(0.85, g.sidechain * intensity)
        if club and g.name in PARTY:  # everything breathes with the kick, or it is just loud
            depth = min(0.92, max(depth, 0.8) * min(1.0, intensity) + 0.05)
        pump = dict(release=0.62 * 60 / a.bpm, shape=1.4) if club and g.form == "tropical" else dict(release=0.55 * 60 / a.bpm, shape=1.0) if big else {}
        band = fx.sidechain(band, sr, kicks, depth=depth, **pump)
        if own is not None:  # it moves with its own kick already, and ours falls on the same beats
            own = fx.sidechain(own, sr, kicks, depth=0.4 * depth, **pump)
        for r in ("bass", "music"):
            if r in buses:  # a riff that hits between the beats must be back sooner than the bass, or half its hits are swallowed
                quick = {"release": 0.36 * 60 / a.bpm, "shape": 1.0} if r == "music" and big and g.name in PARTY else pump
                mine = depth
                if r == "bass" and big and g.name in PARTY and PARTY[g.name].joined:  # a bass that is held ducks for the kick and is there again
                    quick, mine = {"release": BASS_BACK * 60 / a.bpm, "shape": 1.0}, BASS_DUCK
                buses[r] = fx.sidechain(buses[r], sr, kicks, depth=mine, **quick)
        if hook is not None:
            hook = fx.sidechain(hook, sr, kicks, depth=(0.85 if big else 0.6) * depth, **pump)  # the swell back after each kick is half of what makes a drop move
    if own is not None:
        band = band + own
    if club and g.name in PARTY and len(kicks):  # each kick shoves the voice aside for a sixteenth: the crack is heard, the words lose nothing
        inside = [(bars[s.start][0] - 0.01, bars[s.end - 1][-1]) for s in sections if s.kind == "drop"]
        vocal = fx.sidechain(vocal, sr, np.array([t for t in kicks if any(p <= t < q for p, q in inside)]), depth=0.45, release=0.09, shape=1.0)
    throws = [bars[s.end - 1][-1] for s, nxt in zip(sections, sections[1:])
              if form and form.sung[s.end - 1] and (nxt.kind == "drop" or not form.sung[nxt.start])]
    vocal = vocal + _vocal_space(vocal, sr, a, (1 - closeness) * (1 + 1.5 * min(0.4, g.reverb)), throws)
    if hook is not None:
        buses["hook"] = hook
    if big and has_vocal and gains["vocals"] > 0:  # however busy the line-up, the words come through in the drop
        _clear_the_words(buses, vocal * gains["vocals"], band + drums0, busy, form, sections, bars, sr, n)

    if club:  # breakdowns hold back so that drops can hit; without this the singer makes breaks the loudest part
        # First the music against the voice: sparse under a verse, a wall of sound by the build.
        # (The reference lets the band go 5 dB over the singer; stop short of that, words come first.)
        lead_over = {"verse": 4.0, "lift": -2.0, "build": -3.0, "end": 3.0} if g.form == "tropical" else {"intro": 0.5, "verse": 0.5, "lift": 0.0, "build": -0.5, "end": 1.0}
        fill, under = np.zeros(len(bars)), np.zeros(len(bars))
        rest = band + drums0 + sum(buses.values())
        steps = PHRASE * 100 if g.form == "tropical" else 4  # four bars at a time: a verse that starts thin is not evened out by its end
        for s in sections:
            if has_vocal and s.kind in lead_over and (s.kind != "intro" or any(form.sung[s.start : s.end])):
                stop = s.end - (s.kind == "build")
                for p in range(s.start, stop, steps):
                    q = min(p + steps, stop)
                    i = slice(int(bars[p][0] * sr), int(bars[q - 1][-1] * sr))
                    if g.form != "tropical" and _db(vocal[:, i]) < ref - 12:  # hardly a word here: leave it as its neighbours are
                        fill[p:q] = fill[p - 1] if p else 0.0
                    else:
                        fill[p:q] = np.clip(_db(vocal[:, i]) - lead_over[s.kind] - _db(rest[:, i]), -6, 12)
                fill[stop : s.end] = fill[stop - 1]
            elif has_vocal and g.form == "tropical" and s.kind == "drop":  # she sings with the band, not in front of a thin one
                for b in (b for b in range(s.start, s.end) if form.sung[b]):
                    i = slice(int(bars[b][0] * sr), int(bars[b][-1] * sr))
                    under[b] = np.clip(_db(vocal[:, i]) + BAND_OVER - _db(rest[:, i]), 0, 7)
            elif s.kind == "ring":
                fill[s.start : s.end] = fill[s.start - 1]
        if under.any():  # the tune and the chords only: drums and bass stay where the riff had them
            under = np.where(under > 0, np.median(under[[b for s in sections if s.kind == "drop" for b in range(s.start, s.end) if form.sung[b]]]), 0)
            up = _bar_curve(10 ** (under / 20), bars, sr, n, 1.0, ramp=0.05)
            buses = {r: b * up if r in ("music", "hook") else b for r, b in buses.items()}
        lift = _bar_curve(10 ** (fill / 20), bars, sr, n, 1.0, ramp=0.05)
        band, drums0 = band * lift, drums0 * lift
        buses = {r: b * lift for r, b in buses.items()}
        whole = band + drums0 + vocal * gains["vocals"] + sum(buses.values())
        want = np.zeros(len(bars))
        # dB relative to the drop, as measured: the climb is what makes the drop feel big
        # (first and last bar of a section; `_flow` sees to every single bar once everything is mixed)
        path = TROPICAL_PATH if g.form == "tropical" else PARTY_PATH if g.name in PARTY else PATH
        goal = {kind: (p + q) / 2 for kind, (p, q) in path.items()}
        level_of = lambda s: _db(whole[:, int(bars[s.start][0] * sr) : int(bars[s.end - 1][-1] * sr)])  # noqa: E731
        base_db = np.median([level_of(s) for s in sections if s.kind == "drop"])
        for s in sections:
            if s.kind == "ring":  # carries on at the level of the last line; the fade comes at the very end
                want[s.start : s.end] = want[s.start - 1]
                continue
            aim = goal[s.kind] - (4.0 if s.kind == "dj" and s.level < 2 else 0.0)
            want[s.start : s.end] = np.clip(base_db + aim - level_of(s), -12, 6)
            if s.kind == "verse":
                want[s.start : s.end] += np.linspace(-1.0, 1.0, s.end - s.start)
            if s.kind == "build":
                want[s.start : s.end] += np.linspace(-1.0, 1.5, s.end - s.start)
                last = _db(whole[:, int(bars[s.end - 1][0] * sr) : int(bars[s.end - 1][-1] * sr)])
                # The held breath: a step down, never a hole (65 professional drops: 1 to 7 dB below the drop).
                want[s.end - 1] = np.clip(want[s.end - 1] - 1.5, base_db - 5.0 - last, base_db - 2.5 - last)
        ride = _bar_curve(10 ** (want / 20), bars, sr, n, 1.0, ramp=0.02)
        vocal = vocal * ride
        ease = np.zeros(n, dtype=np.float32)  # out of a drop the band falls away over a bar; the voice is there at once
        for s, nxt in zip(sections, sections[1:]):
            fall = (fill + want)[s.end - 1] - (fill + want)[nxt.start]
            if s.kind == "drop" and fall > 0:
                i0, i1 = int(bars[nxt.start][0] * sr), min(n, int(bars[nxt.start][-1] * sr))
                ease[i0:i1] = min(fall, 9.0) * np.linspace(1, 0, i1 - i0)
        ride = ride * 10 ** (ease / 20)
        band, drums0 = band * ride, drums0 * ride
        buses = {r: b * ride for r, b in buses.items()}
    mix = band + drums0 + vocal * gains["vocals"] + sum(buses.values())
    if effects is not None:
        mix = mix + effects
    if club:
        mix = _flow(mix, sections, bars, sr, path)
    for s in sections:
        if s.kind == "ring":
            i, j = int(bars[s.start][0] * sr), int(bars[s.end - 1][-1] * sr)
            _ring_out(mix, i + (j - i) // 4, j)
    return mix.astype(np.float32), a, sections
