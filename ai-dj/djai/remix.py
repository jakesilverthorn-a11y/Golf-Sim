"""The remix engine: rebuild a song around its vocals, the way a producer would.

  1. Everything from the original goes through one beat-accurate time map (warp.py) onto a
     perfectly steady grid, so singer, band and new parts speed up together and stay together.
  2. The song's structure (intro, verses, choruses, breakdowns) decides what plays when. New
     parts enter on phrase lines, build into the choruses and get out of the way in quiet
     sections. The song's own intro stays its own intro.
  3. Where new drums and bass play, the original drums and bass are gone; the original
     instruments sit underneath as colour instead of competing.
  4. Levels are set relative to the vocal, which stays on top.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import effects as fx
from . import warp as wp
from .analysis import Analysis, retime
from .audio import fit_length
from .genres import Genre
from .instruments import Layer, render_layers, role

PHRASE = 8
DJ_KIT = [
    Layer("kick", "X...X...X...X...", follow_energy=False),
    Layer("openhat", "..x...x...x...x.", gain_db=-12, follow_energy=False),
    Layer("clap", "....x.......x...", gain_db=-8, follow_energy=False),
]
SUSTAINED = {"pad", "strings", "choir", "piano", "rhodes", "organ", "strum", "guitar", "accordion", "vibes"}
BIG = {"supersaw", "lead", "brass", "crash", "power", "chip"}
LIGHT_DRUMS = {"hat", "shaker", "tambourine", "rim", "conga", "clave"}
KICKS = ("kick", "kick808", "hardkick")

# New-part levels relative to the vocal in the loudest sections, dB: drums, bass, music
BALANCE = {"Electronic": (0.0, -3.5, -6.0), "Hip-hop & R&B": (-0.5, -3.0, -8.0), "Latin & global": (-1.0, -4.0, -7.0),
           "Band & acoustic": (-3.0, -5.0, -6.0), "Chill": (-6.0, -7.0, -8.0)}
# How much of the original instruments stays at each level of arrangement
KEEP_ELECTRONIC = (1.0, 0.9, 0.6, 0.4)
KEEP_BAND = (1.0, 0.85, 0.7, 0.55)


@dataclass
class Section:
    start: int  # bar
    end: int
    level: int  # 0 original only, 1 light, 2 groove, 3 full
    build: bool = False  # ends in a build-up


def _db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-6) if x.size else -120.0


def _bar_db(x: np.ndarray, sr: int, bars: list[np.ndarray]) -> np.ndarray:
    return np.array([_db(x[:, int(b[0] * sr) : int(b[-1] * sr)]) for b in bars])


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
    out = {k: wp.warp(v, sr, src, dst, semitones, k == "vocals", k == "vocals") for k, v in stems.items()}
    size = int(round(dst[-1] * sr))
    out = {k: fit_length(v, size) for k, v in out.items()}
    first = int(np.argmax(inside))
    steady = Analysis(bpm=60 / period, beats=grid[0] + np.arange(-first, len(grid) + 8) * period, downbeat=a.downbeat,
                      key_root=a.key_root, mode=a.mode, chords=list(a.chords), duration=size / sr, meter=a.meter)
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


def _loud_db(x: np.ndarray, sr: int, bars: list[np.ndarray], use: list[int]) -> float | None:
    """Typical level of a bus over the bars where it plays."""
    seg = [_db(x[:, int(bars[b][0] * sr) : int(bars[b][-1] * sr)]) for b in use if b < len(bars)]
    seg = [s for s in seg if s > -70]
    return float(np.median(seg)) if seg else None


def _level_vocal(v: np.ndarray, sr: int) -> np.ndarray:
    """Clean and even out the vocal: no rumble, quiet lines still audible over a full track."""
    v = fx.highpass(v, sr, 90, order=2)
    hop = sr // 20
    m = v.shape[1] // hop + 1
    e = np.sqrt(np.array([np.mean(v[:, i * hop : (i + 1) * hop] ** 2) if i * hop < v.shape[1] else 0 for i in range(m)]) + 1e-12)
    e = np.convolve(np.pad(e, 6, mode="edge"), np.hanning(13) / np.hanning(13).sum(), mode="valid")
    ref = np.percentile(e, 80) + 1e-9
    rel = e / ref
    gain = np.clip(rel, 0.05, None) ** -0.35  # about 1.5:1 upward/downward levelling
    gain = np.clip(gain, 0.7, 1.9)
    gain *= np.clip((rel - 0.012) / 0.03, 0, 1)  # what's far below the singing is only bleed
    t = np.arange(v.shape[1]) / hop - 0.5
    return (v * np.interp(t, np.arange(m), gain)).astype(np.float32)


# ---------------------------------------------------------------- DJ intro and outro

def _resequence(stems, sr, a: Analysis, order: list[int], vocal_from: int, vocal_to: int,
                pickup: float = 0.5) -> tuple[dict, Analysis]:
    """Play the song's bars in a new order. Vocals only sound inside [vocal_from, vocal_to) positions."""
    bars = a.bars()
    size = int(round((bars[0][-1] - bars[0][0]) * sr))
    x = int(0.012 * sr)
    n = size * len(order)
    out = {}
    for name, y in stems.items():
        buf = np.zeros((2, n + x), dtype=np.float32)
        i = 0
        while i < len(order):  # copy unbroken runs in one piece; cross-fade only where the order jumps
            j = i + 1
            while j < len(order) and order[j] == order[j - 1] + 1:
                j += 1
            on = i * size
            s0 = int(round(bars[order[i]][0] * sr))
            want = (j - i) * size
            if name == "vocals":
                a0, a1 = max(i, vocal_from), min(j, vocal_to)
                if a1 <= a0:
                    i = j
                    continue
                lead = int(size * pickup) if a0 == vocal_from else 0  # keep the pick-up words before the first bar
                on, s0, want = a0 * size - lead, s0 + (a0 - i) * size - lead, (a1 - a0) * size + lead
                if on < 0:
                    s0, want, on = s0 - on, want + on, 0
            if s0 < 0:
                on, want, s0 = on - s0, want + s0, 0
            seg = y[:, s0 : s0 + want + x].copy()
            m = seg.shape[1]
            if m > 2 * x:
                seg[:, :x] *= np.linspace(0, 1, x)
                seg[:, -x:] *= np.linspace(1, 0, x)
                m = min(m, buf.shape[1] - on)
                buf[:, on : on + m] += seg[:, :m]
            i = j
        out[name] = buf[:, :n]
    beat = (bars[0][-1] - bars[0][0]) / 4
    seq = replace(a, beats=np.arange(len(order) * 4 + 1) * beat, downbeat=0, duration=n / sr,
                  chords=[a.chords[min(b, len(a.chords) - 1)] for b in order] if a.chords else [])
    return out, seq


def _extend(stems, sr, a, sections, first_sung, n_bars, intro, outro):
    """A club intro/outro built from the song's own music. The groove carries straight into the
    first verse; the song's original slow intro becomes the bed of the new one."""
    start = max([s.start for s in sections if s.start <= first_sung], default=0)
    start += (first_sung - start) // 4 * 4  # no waiting around: the singer arrives as the intro ends
    pickup = 0.5  # bars of singing allowed over the end of the intro
    for s in sections:
        if s.start == first_sung + 1:  # the first line leads into the phrase from the bar before
            start, pickup = s.start, 1.0
    end = max(s.end for s in sections if s.level >= 1 or s.start == sections[-1].start)
    if outro and end - start > 8:
        end -= (end - start) % 4  # stray bars at the end would push the outro off the phrase
    loud = next((s for s in sections if s.level == 3), sections[-1])

    def loop(first, last, count):
        return [first + i % max(1, last - first) for i in range(count)]

    span = min(PHRASE, loud.end - loud.start)
    if not intro:
        start = 0
    head = loop(max(0, start - PHRASE), start, intro) if start >= 4 else loop(loud.start, loud.start + span, intro)
    tail = loop(loud.start, loud.start + span, outro)
    body = list(range(start, end))
    order = head + body + tail
    new, seq = _resequence(stems, sr, a, order, len(head), len(head) + len(body), pickup if intro else 0)
    secs = [Section(0, len(head) // 2, 1), Section(len(head) // 2, len(head), 2)] if len(head) >= 2 else []
    for s in sections:
        if s.end <= start or s.start >= end:
            continue
        lv = s.level
        if intro and s.start == start:
            lv = max(2, lv)  # the beat doesn't stop when the singer comes in
        secs.append(replace(s, start=max(s.start, start) - start + len(head), end=min(s.end, end) - start + len(head), level=lv))
    base = len(head) + len(body)
    if outro:
        secs += [Section(base, base + outro // 2, 2), Section(base + outro // 2, base + outro, 1)]
    return new, seq, [s for s in secs if s.end > s.start]


# ---------------------------------------------------------------- the whole thing

def build(stems: dict[str, np.ndarray], sr: int, a: Analysis, g: Genre, extra: list[Layer], *, rate: float, beat_mult: float,
          semitones: float = 0.0, gains: dict[str, float] | None = None, intensity: float = 1.0, builds: bool = False,
          intro: int = 0, outro: int = 0, voice=None, overlay: bool = False, fixed: frozenset = frozenset(), say=lambda m: None, notes: list[str] | None = None) -> tuple[np.ndarray, Analysis, list[Section]]:
    """Returns (mix before mastering, analysis of the result, its sections). `voice` re-voices the vocal stem.

    overlay: no genre, just added parts - the original stays whole underneath.
    fixed: stems whose level the user set by hand; the arrangement leaves those alone.
    """
    notes = notes if notes is not None else []
    gains = {"vocals": 1.0, "drums": 1.0, "bass": 1.0, "other": 1.0, **(gains or {})}
    electronic = g.category in ("Electronic", "Hip-hop & R&B", "Latin & global") or g.builds
    k = min(1.0, intensity)

    stems, a = warp_stems(stems, sr, a, rate, semitones, say)
    if beat_mult != 1.0:
        a = retime(a, 1.0, 0, beat_mult)
    sections, first_sung, n_bars = plan_sections(stems, sr, a, electronic)
    if voice is not None and gains["vocals"] > 0:
        stems["vocals"] = fit_length(voice(stems["vocals"], a), stems["vocals"].shape[1])
    if intro or outro:
        say("building the DJ intro and outro from the song's own music")
        stems, a, sections = _extend(stems, sr, a, sections, first_sung, n_bars, intro, outro)
    bars = a.bars()
    n = stems["vocals"].shape[1]
    level = np.zeros(len(bars), dtype=int)
    for s in sections:
        level[s.start : s.end] = s.level
    notes.append("arrangement: " + describe(sections, a))

    # ---- new parts, one bus per role
    everything = list(g.layers) + list(extra)
    extra_ids = set(range(len(g.layers), len(everything)))
    parts = arrange(everything, sections, electronic, builds, extra_ids)
    if overlay and (intro or outro) and not any(role(l.sound) == "drums" for l in everything):
        edge = [b for s in sections for b in range(s.start, s.end) if b < intro or b >= sections[-1].end - outro]
        parts += [replace(l, bars=edge) for l in DJ_KIT]
    if parts:
        say(f"playing {len(parts)} parts on the song's beat and chords: " + ", ".join(dict.fromkeys(l.name for l in parts)))
    buses, kicks = {}, np.array([])
    for r in ("drums", "bass", "music"):
        mine = [l for l in parts if (role(l.sound) if l.sound not in ("riser", "impact") else "fx") == r]
        if mine:
            buses[r], hits = render_layers(mine, a, sr, n, swing=g.swing, shuffle=g.shuffle, humanize=0.5 * g.humanize)
            if r == "drums":
                kicks = np.sort(np.concatenate([hits.get(l.name, np.array([])) for l in mine if l.sound in KICKS] or [np.array([])]))
    fxl = [l for l in parts if l.sound in ("riser", "impact")]
    effects = render_layers(fxl, a, sr, n)[0] if fxl else None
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
    w = _bar_curve(((lv >= bass_need) & new_bass).astype(float) * k, bars, sr, n, 0.0)
    other = other * (1 - w) + thin * w
    other = other * _bar_curve(g_other, bars, sr, n, 1.0) * gains["other"]
    drums0 = stems["drums"] * _bar_curve(g_drums, bars, sr, n, 1.0) * gains["drums"]
    bass0 = stems["bass"] * _bar_curve(g_bass, bars, sr, n, 1.0) * gains["bass"]
    if builds:  # the music thins out into each drop
        for s in (s for s in sections if s.build):
            i0, i1 = int(bars[s.end - 2][0] * sr), int(bars[s.end - 1][-1] * sr)
            ramp = np.linspace(0, 1, i1 - i0) ** 1.5
            for buf in (other, buses.get("music")):
                if buf is not None:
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
    loud = list(np.where(level == 3)[0])
    for r, buf in buses.items():
        now = _loud_db(buf, sr, bars, loud) or _loud_db(buf, sr, bars, list(range(len(bars))))
        if now is not None:
            buses[r] = buf * 10 ** ((ref + target[r] + g.instruments_db + 20 * np.log10(max(intensity, 0.05)) - now) / 20)
    if effects is not None:
        effects = effects * 10 ** ((ref - 7 - _db(effects[:, np.abs(effects).max(axis=0) > 1e-3])) / 20)

    # ---- space and movement
    if "music" in buses:
        m = fx.chorus(buses["music"], sr, mix=0.35)
        m = fx.reverb(m, sr, size=1.8, mix=min(0.45, 0.12 + g.reverb * k))
        if g.delay:
            m = fx.delay(m, sr, 45.0 / a.bpm, mix=min(0.4, g.delay * k))
        buses["music"] = m
    band = other + bass0
    if g.sidechain and len(kicks):
        depth = min(0.85, g.sidechain * intensity)
        band = fx.sidechain(band, sr, kicks, depth=depth)
        for r in ("bass", "music"):
            if r in buses:
                buses[r] = fx.sidechain(buses[r], sr, kicks, depth=depth)
        vocal = fx.sidechain(vocal, sr, kicks, depth=0.12 * depth)
    vocal = fx.reverb(fx.eq(vocal, sr, 0, 0.5, 1.5), sr, size=1.8, mix=0.06 + 0.35 * min(0.3, g.reverb), predelay=0.03)
    if g.delay or electronic:
        vocal = fx.delay(vocal, sr, 45.0 / a.bpm, feedback=0.25, mix=0.07)

    mix = band + drums0 + vocal * gains["vocals"] + sum(buses.values())
    if effects is not None:
        mix = mix + effects
    return mix.astype(np.float32), a, sections
