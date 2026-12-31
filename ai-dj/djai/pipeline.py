"""The transform pipeline: song in -> analysed -> split into stems -> re-timed -> re-styled -> mastered song out.

Order of work:
  1. analyse tempo, beats, key and chords
  2. remix type (slowed + reverb, nightcore, karaoke ...) and speed/pitch "varispeed"
  3. tempo for the genre, key change
  4. with a genre or added parts: rebuild the song around its vocals (remix.py)
     otherwise: just change speed/key/stem levels/voice
  5. optional mash-up with a second song, matched to this one's tempo and key
  6. genre sound, effects, mix controls, AI rendition, mastering
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import effects as fx
from . import palette, remix, warp
from .analysis import Analysis, analyze, refine_with_stems, retime
from .audio import SR, fit_length
from .genres import GENRES, Genre, fuse
from .genres import get as get_genre
from .instruments import Layer, render_layers, step_grid
from .progress import Mistake
from .voice import VoiceOptions, follows_notes

MAX_RATE_CHANGE = 1.35  # beyond this, automatic genre tempo changes start to sound processed


# ---------------------------------------------------------------- remix types

@dataclass(frozen=True)
class Mode:
    label: str
    description: str
    varispeed: float = 0.0  # semitones of speed+pitch change (like a turntable)
    stems: dict = field(default_factory=dict)  # stem gains this mode multiplies in
    effects: tuple = ()  # (effect name, amount)
    intro_bars: int = 0
    outro_bars: int = 0
    stutter: int = 0
    reverse: bool = False
    tape_stop: bool = False


MODES: dict[str, Mode] = {
    "none": Mode("Normal", "No special remix type."),
    "slowed_reverb": Mode("Slowed + reverb", "Dreamy, slowed down and washed in reverb.", varispeed=-3,
                          effects=(("reverb", 0.9), ("warm", 0.5))),
    "slowed": Mode("Slowed", "Slower and deeper, like a record played at the wrong speed.", varispeed=-3),
    "sped_up": Mode("Sped up", "Faster and higher - the TikTok version.", varispeed=3),
    "nightcore": Mode("Nightcore", "Much faster and higher, bright and energetic.", varispeed=4,
                      effects=(("bright", 0.6),)),
    "vaporwave": Mode("Vaporwave", "Slow, woozy, chorus-drenched 80s-mall nostalgia.", varispeed=-4,
                      effects=(("chorus", 0.6), ("warm", 0.8), ("reverb", 0.7), ("lofi", 0.35))),
    "chopped_screwed": Mode("Chopped & screwed", "Very slow and deep with chopped repeats (Houston style).",
                            varispeed=-5, stutter=4, effects=(("echo", 0.5),)),
    "8d": Mode("8D audio", "The music circles around your head. Use headphones.", effects=(("8d", 1.0),)),
    "instrumental": Mode("Instrumental / karaoke", "Removes the vocals.", stems={"vocals": 0.0}),
    "acapella": Mode("A cappella", "Just the vocals.", stems={"drums": 0.0, "bass": 0.0, "other": 0.0},
                     effects=(("reverb", 0.3),)),
    "drumless": Mode("Drumless", "The song without its drums.", stems={"drums": 0.0}),
    "bassless": Mode("No bass", "The song without its bass line.", stems={"bass": 0.0}),
    "extended": Mode("Extended DJ mix", "Adds an intro and outro made from the song's own music with the beat building up, so DJs can mix in and out.",
                     intro_bars=16, outro_bars=16),
    "stutter": Mode("Glitch / stutter", "Beat-repeat glitches at the end of phrases.", stutter=4),
    "tape_stop": Mode("Tape stop ending", "Ends like a turntable being switched off.", tape_stop=True),
    "reverse": Mode("Reversed", "The whole song backwards.", reverse=True),
    "radio": Mode("Old radio", "Through a 1940s radio.", effects=(("telephone", 0.7), ("lofi", 0.6))),
    "underwater": Mode("Underwater", "Heard from the bottom of the pool.", effects=(("underwater", 1.0), ("reverb", 0.4))),
}


# ---------------------------------------------------------------- effects with an amount (0..1)

def _dotted_eighth(a: Analysis) -> float:
    return 0.75 * 60.0 / max(a.bpm, 1)


def _beat(a: Analysis) -> float:
    return 60.0 / max(a.bpm, 1)


def _blend(dry: np.ndarray, wet: np.ndarray, amount: float) -> np.ndarray:
    return ((1 - amount) * dry + amount * wet).astype(np.float32)


def _gate(y, sr, a, amt):
    steps = np.concatenate([step_grid(b) for b in a.bars()] + [np.array([a.bars()[-1][-1]])]) if a.bars() else np.array([0.0])
    pre = np.arange(0, steps[0], 60 / max(a.bpm, 1) / 4)
    return fx.gate(y, sr, np.concatenate([pre, steps]), depth=0.9 * amt)


EffectFn = Callable[[np.ndarray, int, Analysis, float], np.ndarray]
EFFECTS: dict[str, tuple[str, EffectFn]] = {
    "reverb": ("Reverb", lambda y, sr, a, k: fx.reverb(y, sr, size=1.6 + 1.4 * k, mix=0.35 * k)),
    "echo": ("Echo (dotted 1/8)", lambda y, sr, a, k: fx.delay(y, sr, _dotted_eighth(a), feedback=0.25 + 0.25 * k, mix=0.4 * k)),
    "chorus": ("Chorus", lambda y, sr, a, k: fx.chorus(y, sr, mix=k)),
    "flanger": ("Flanger", lambda y, sr, a, k: fx.flanger(y, sr, mix=k, rate=a.bpm / 60 / 16)),
    "phaser": ("Phaser", lambda y, sr, a, k: fx.phaser(y, sr, mix=0.8 * k, rate=a.bpm / 60 / 8)),
    "tremolo": ("Tremolo (1/8)", lambda y, sr, a, k: fx.tremolo(y, sr, 2 / _beat(a), depth=0.7 * k)),
    "gate": ("Trance gate", _gate),
    "autopan": ("Auto-pan", lambda y, sr, a, k: fx.autopan(y, sr, 1 / (4 * _beat(a)), depth=k)),
    "8d": ("8D audio", lambda y, sr, a, k: _blend(y, fx.eight_d(y, sr, period=max(4.0, 16 * _beat(a))), k)),
    "lofi": ("Lo-fi", lambda y, sr, a, k: _blend(y, fx.vinyl(fx.lowpass(fx.bitcrush(y, sr, 11), sr, 5000), sr, 0.6), k)),
    "telephone": ("Telephone", lambda y, sr, a, k: _blend(y, fx.saturate(fx.bandpass(y, sr, 400, 3200), 3.0), k)),
    "underwater": ("Underwater", lambda y, sr, a, k: fx.lowpass(y, sr, 4000 * (1 - k) + 450 * k)),
    "bassboost": ("Bass boost", lambda y, sr, a, k: fx.eq(y, sr, low_db=8 * k)),
    "bright": ("Bright", lambda y, sr, a, k: fx.eq(y, sr, high_db=6 * k)),
    "warm": ("Warm (darker)", lambda y, sr, a, k: fx.lowpass(fx.eq(y, sr, low_db=2 * k), sr, 16000 - 10000 * k, order=2)),
    "distortion": ("Distortion", lambda y, sr, a, k: fx.saturate(y, 1 + 5 * k, k)),
    "bitcrush": ("Bitcrusher", lambda y, sr, a, k: _blend(y, fx.bitcrush(y, sr, int(round(12 - 7 * k)), 22050 - int(14000 * k)), min(1, 0.5 + k))),
    "wide": ("Stereo wide", lambda y, sr, a, k: fx.stereo_width(y, 1 + 0.8 * k)),
    "mono": ("Mono", lambda y, sr, a, k: fx.stereo_width(y, 1 - k)),
    "pump": ("Sidechain pump", lambda y, sr, a, k: fx.sidechain(y, sr, a.beats, 0.75 * k)),
    "buildup": ("Filter sweep", lambda y, sr, a, k: _blend(y, fx.filter_sweep(y, sr), k)),
    "stutter": ("Stutter", lambda y, sr, a, k: fx.stutter(y, sr, a.bars(), every=max(1, int(round(8 - 6 * k))))),
    "tapestop": ("Tape stop ending", lambda y, sr, a, k: fx.tape_stop(y, sr, 0.6 + 2.4 * k)),
}
EXTRA_EFFECTS = EFFECTS  # older name
EFFECT_ALIASES = {"nightcore": None, "slowed": None, "vaporwave": None}  # these are remix types now


def parse_effect(spec: str) -> tuple[str, float]:
    """'reverb' -> ('reverb', 0.6); 'reverb=0.3' -> ('reverb', 0.3)."""
    name, _, amt = spec.partition("=")
    name = name.strip().lower().replace("-", "").replace(" ", "")
    amount = float(amt) if amt else 0.6
    if name not in EFFECTS:
        raise ValueError(f"unknown effect '{name}'. Choose from: {', '.join(EFFECTS)}")
    return name, max(0.0, min(1.0, amount))


# ---------------------------------------------------------------- options

@dataclass
class TransformOptions:
    genre: Genre | None = None
    mode: str = "none"  # remix type, see MODES
    title: str = ""  # the song's name or file name; helps to find the chorus
    bpm: float | None = None  # exact target tempo
    beat: float | None = None  # with bpm: count the song at double (2) or half (0.5) time; None = decide
    tempo: float | None = None  # tempo multiplier, e.g. 1.1 = 10% faster (pitch stays)
    semitones: float = 0.0  # key change (tempo stays)
    auto_key: bool = False  # with semitones 0 and a genre: let the key follow the speed, see natural_key
    varispeed: float = 0.0  # speed AND pitch together, in semitones (like a turntable)
    # genre mash-up / custom parts
    drums_from: str | Genre | None = None  # e.g. genre=country, drums_from=trap
    instruments_from: str | Genre | None = None
    layers: list[Layer] | None = None  # replaces the genre's parts entirely
    add: list[Layer] = field(default_factory=list)  # extra instrument parts on top
    intensity: float = 1.0  # how strongly the genre is applied (0 = only tempo/key, 1.5 = extra)
    swing: float | None = None
    builds: bool | None = None  # snare roll + riser + impact before big drops (None = genre default)
    # the original recording
    closeness: float = 0.75  # how near the singer sounds: 1 = right at your ear, 0 = as far off as the record
    drop_sound: str = "match"  # "match" = instruments heard in the song, "style" = the style's own, or a name from palette.FAMILIES
    take: int = 0  # another line-up for the drop: 0 = the one that suits the song, 1 = the next, ...
    chorus: list[float] = field(default_factory=list)  # seconds into the song where choruses start; empty = find them
    timing: float = 0.85  # how firmly the singer's words are pulled onto the new beat (0 = as sung)
    voice: VoiceOptions | None = None
    stems: dict[str, float] = field(default_factory=dict)  # vocals/drums/bass/other gain overrides
    separation: str = "auto"  # auto | neural | fast | demucs
    remove_drums: bool = False
    # mash-up with a second song
    mashup: np.ndarray | None = None
    mashup_part: str = "vocals"  # vocals | instrumental | drums | full
    mashup_level: float = 1.0
    # effects & mix
    effects: list[str] = field(default_factory=list)  # "reverb" or "reverb=0.4", see EFFECTS
    eq: tuple[float, float, float] = (0.0, 0.0, 0.0)  # low / mid / high dB
    low_cut: float = 0.0
    high_cut: float = 0.0
    width: float = 1.0
    loudness: float = -14.0  # target RMS dB of the master
    fade_in: float = 0.01
    fade_out: float = 0.5
    # arrangement
    intro_bars: int = 0  # DJ intro built from the song's own music
    outro_bars: int = 0
    stutter: int = 0  # beat-repeat every N bars (0 = off)
    tape_stop: bool = False
    reverse: bool = False
    # generative AI pass
    ai_backend: str | None = None  # "replicate" | "local" | None
    ai_mix: float = 1.0  # 1 = only the AI rendition, 0.5 = blend with the DSP version
    ai_prompt: str | None = None
    start: float = 0.0  # seconds: process only part of the song
    end: float | None = None


@dataclass
class TransformResult:
    audio: np.ndarray
    sr: int
    original: Analysis
    final: Analysis
    rate: float
    notes: list[str]
    sections: list[dict] = field(default_factory=list)  # {"name", "start", "end"} in seconds
    choruses: list[float] = field(default_factory=list)  # where the drops' choruses start in the original song
    beat: float = 1.0  # 2: counted at double time, 0.5: at half time
    semitones: float = 0.0  # how far the key was moved
    vocals: float = 1.0  # how loud the singer was kept, before the voice's own level; 0 = left out

    def _peaks(self, count: int = 600) -> list[float]:
        mono = np.abs(self.audio).max(axis=0)
        edges = np.linspace(0, len(mono), count + 1).astype(int)
        return [round(float(np.sqrt(np.mean(mono[a:b] ** 2))), 3) if b > a else 0.0 for a, b in zip(edges, edges[1:])]

    def summary(self) -> dict:
        return {
            "original": self.original.summary(),
            "result": {"bpm": round(self.final.bpm, 1), "key": self.final.key, "duration_sec": round(self.audio.shape[1] / self.sr, 1)},
            "tempo_rate": round(self.rate, 3),
            "notes": self.notes,
            "sections": self.sections,
            "choruses": [round(t, 1) for t in self.choruses],
            "vocals": round(self.vocals, 3),
            "beat": self.beat,
            "semitones": self.semitones,
            "peaks": self._peaks(),
        }


_ANALYSED: OrderedDict = OrderedDict()


def analyse_once(y: np.ndarray, sr: int, say=lambda m: None) -> Analysis:
    """analyze(), remembered for the last few songs: loading a song and remixing it ask the same thing."""
    key = f"{sr}-{hashlib.sha1(np.ascontiguousarray(y).tobytes()).hexdigest()}"
    if key not in _ANALYSED:
        found = analyze(y, sr, say)
        if found.rough:  # try the good beat detector again next time
            return found
        _ANALYSED[key] = found
        while len(_ANALYSED) > 4:
            _ANALYSED.popitem(last=False)
    return copy.deepcopy(_ANALYSED[key])


def choose_rate(bpm: float, lo: float, hi: float) -> tuple[float, float]:
    """Pick (rate, beat_mult) that brings `bpm` into [lo, hi]. The singer moves by `rate` too.

    beat_mult lets a 64 BPM ballad count as 128 (double time) instead of being sped up 2x.
    Aims for the middle of the range when that's close: at the very edge of a genre's tempo the
    vocal barely changes and the remix feels like a slow song with fast drums on it. A style with a
    narrow range has a speed of its own and gets it even when the song is already inside. For the same
    reason a double-time reading that would also slow the singer down (or a half-time one that
    would speed them up) only wins when nothing else is near.
    """
    centre = math.sqrt(lo * hi)
    best = (math.inf, 1.0, 1.0)
    for mult in (1.0, 2.0, 0.5):
        eff = bpm * mult
        target = min(max(eff, lo), hi)
        cost = abs(math.log(target / eff)) + (0.0 if mult == 1.0 else 0.04)
        own = hi / lo < 1.08
        if (own or not lo <= eff <= hi) and abs(math.log(centre / eff)) < (0.2 if own else 0.16):
            target = centre
        rate = target / eff
        if (mult == 2.0 and rate < 0.97) or (mult == 0.5 and rate > 1.03):
            cost += 0.15
        if rate < 1 / MAX_RATE_CHANGE:  # too fast to slow down that far: count it in half time instead
            cost += 1.0
        if cost < best[0]:
            best = (cost, rate, mult)
    _, rate, mult = best
    rate = min(max(rate, 1 / MAX_RATE_CHANGE), MAX_RATE_CHANGE)
    return rate, mult


def rate_for(bpm: float, g: Genre) -> tuple[float, float]:
    """The style's own speed for this song. Where that would drag the singer, a style that also exists in a slower
    pulse takes that one and moves them on instead: Kygo took a song of 67 (counted here as 134) to 80, not down to 100."""
    rate, mult = choose_rate(bpm, *g.bpm_range)
    if g.slow_range and rate < 0.87:
        slow = math.sqrt(g.slow_range[0] * g.slow_range[1]) / (bpm / 2)
        if 1.0 <= slow <= 1.25:
            return slow, 0.5
    return rate, mult


def natural_key(rate: float, root: int) -> int:
    """Semitones to move everything, singer and band, so that a new speed sounds sung and not wound up.

    People sing a faster take a little higher. Half of what a turntable would do keeps the voice believable; a step at
    most for ordinary changes (FERDYN moved Hot N Cold up one; Kygo sped a singer up by 20% and moved nothing).
    Between two equal choices the one whose bass note a club system plays best (E to A) wins."""
    turn = 12 * math.log2(rate)
    if abs(turn) < 0.9:  # within 5%: nobody notices the speed, leave the key alone
        return 0
    low = lambda s: min(2, max(0, 4 - (root + s) % 12, (root + s) % 12 - 9))  # noqa: E731
    way = 1 if turn > 0 else -1
    return min((0, way, 2 * way), key=lambda s: abs(s - 0.45 * turn) + 0.12 * low(s))


def _resolve_genre(opts: TransformOptions) -> Genre | None:
    g = get_genre(opts.genre) if isinstance(opts.genre, str) else opts.genre
    as_genre = lambda x: get_genre(x) if isinstance(x, str) else x  # noqa: E731
    drums_from, music_from = as_genre(opts.drums_from), as_genre(opts.instruments_from)
    if g is None and (drums_from or music_from):
        g = music_from or drums_from
    if g and (drums_from or music_from):
        g = fuse(g, drums_from, music_from)
    if g and opts.layers is not None:
        g = replace(g, layers=list(opts.layers))
    if g and opts.swing is not None:
        g = replace(g, swing=opts.swing)
    return g


def _choose_palette(wish: str, band: np.ndarray, sr: int, say) -> palette.Palette:
    """The drop's instruments: heard in the song, named by the user, or left to the style."""
    if wish == "style":
        return palette.Palette(voiced=False)
    if wish in palette.KITS:
        return palette.Palette(wish, front=True)
    if wish != "match":
        raise ValueError(f"unknown drop sound {wish!r}; choose match, style, or one of: {', '.join(palette.FAMILIES)}")
    say("listening for the instruments in this song")
    heard = palette.listen(band, sr, say)
    return palette.Palette(*palette.choose(heard), heard=tuple(heard.items()))


def _key_distance(src_root: int, src_mode: str, dst_root: int, dst_mode: str) -> int:
    """Semitones to move a song from one key to another (relative major/minor count as the same)."""
    rel = lambda r, m: r if m == "major" else (r + 3) % 12  # noqa: E731
    d = (rel(dst_root, dst_mode) - rel(src_root, src_mode)) % 12
    return d - 12 if d > 6 else d


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


# ---------------------------------------------------------------- the pipeline

def transform(y: np.ndarray, sr: int = SR, opts: TransformOptions | None = None,
              progress: Callable[[str], None] | None = None) -> TransformResult:
    opts = opts or TransformOptions()
    say = progress or (lambda msg: None)
    notes: list[str] = []

    if opts.mode not in MODES:
        raise ValueError(f"unknown remix type '{opts.mode}'. Choose from: {', '.join(MODES)}")
    mode = MODES[opts.mode]
    g = _resolve_genre(opts)
    intensity = max(0.0, opts.intensity)
    effects = [parse_effect(e) if isinstance(e, str) else e for e in opts.effects if e not in EFFECT_ALIASES]
    for legacy in [e for e in opts.effects if e in EFFECT_ALIASES]:  # "nightcore" etc. as an effect name
        if opts.mode == "none":
            mode = MODES[legacy]
    effects = list(mode.effects) + effects

    if opts.ai_backend:
        _ready_for_ai(opts, g)

    if opts.start or opts.end:
        length = y.shape[1] / sr
        if min(opts.end or length, length) - opts.start < 3:
            raise Mistake(f"Nothing to remix there: the song is {int(length // 60)}:{int(length % 60):02d} long, and the part to use "
                          "must be at least three seconds. Check \"Start at\" and \"End at\".")
        y = y[:, int(opts.start * sr) : int(opts.end * sr) if opts.end else None]

    say("analysing tempo, key and chords")
    original = analyse_once(y, sr, say)

    # ---- a genre or added parts means rebuilding the song around its vocals (remix.py)
    parts = list(opts.add) + (list(opts.layers) if g is None and opts.layers else [])
    intro, outro = opts.intro_bars or mode.intro_bars, opts.outro_bars or mode.outro_bars
    rebuild = bool((g and intensity > 0) or parts or intro or outro) and len(original.bars()) >= 4
    stems, off, colours = None, 0.0, None
    on_notes = bool(opts.voice and opts.voice.active and follows_notes(opts.voice))
    if rebuild:
        from . import stems as splitter

        stems = splitter.separate(y, sr, method=opts.separation, progress=say)
        say("reading the chords without the singing in the way")
        original = refine_with_stems(original, stems, sr)
        sung = stems["vocals"]
        if opts.closeness > 0 and opts.stems.get("vocals", 1.0) > 0 and mode.stems.get("vocals", 1.0) > 0:
            dry = splitter.dry_vocal(stems["vocals"], sr, say)
            if dry is not None:
                room = stems["vocals"] - dry
                stems["vocals"] = dry + room * (1 - min(1.0, opts.closeness * 1.2)) ** 1.5
                notes.append("took the room echo off the singer")
        off = palette.tuning(stems["other"] + stems["bass"], sr) if (g and intensity > 0) or parts or on_notes else 0.0
        off = off if abs(off) >= 5 else 0.0
        if off:
            notes.append(f"the recording is tuned {abs(off):.0f} cents {'sharp' if off > 0 else 'flat'}; moved it to match the new instruments")
        if g and g.category == "Electronic" and intensity > 0:
            colours = replace(_choose_palette(opts.drop_sound, stems["other"], sr, say), take=max(0, int(opts.take)))
        if original.meter == 3:
            notes.append("this song sounds like it's in 3/4; the new parts are in 4/4, so they may not sit well")

    # ---- speed + pitch together (turntable style). Whole semitones so chords stay in tune.
    vs = int(round(opts.varispeed or mode.varispeed))
    sped = 2 ** (vs / 12)
    current = original
    if vs:
        speed = 2 ** (vs / 12)
        say(f"varispeed {speed:.3f}x ({vs:+d} semitones)")
        y = fx.varispeed(y, sr, speed)
        if stems:
            stems = {k: fit_length(fx.varispeed(v, sr, speed), y.shape[1]) for k, v in stems.items()}
        current = retime(original, speed, vs)
        notes.append(f"{mode.label if mode.varispeed else 'varispeed'}: {speed:.2f}x speed, {vs:+d} semitones")

    # ---- tempo & key
    semitones = opts.semitones
    beat_mult = 1.0
    if opts.bpm:
        rate = opts.bpm / current.bpm
        # if they asked for something near double/half, they probably mean the other pulse
        if opts.beat:  # the same remix a little faster: count it the way it was counted before
            beat_mult = opts.beat
        elif g and intensity > 0:
            beat_mult = choose_rate(current.bpm, opts.bpm, opts.bpm)[1]
        rate /= beat_mult
        for m in (2.0, 0.5) if not opts.beat and not (g and intensity > 0) else ():
            if abs(math.log(opts.bpm / (current.bpm * m))) < abs(math.log(rate)) - 0.2:
                rate, beat_mult = opts.bpm / (current.bpm * m), m
    elif opts.tempo:
        rate = opts.tempo
    elif g and not vs and intensity > 0:
        rate, beat_mult = rate_for(current.bpm, g)
    else:
        rate = 1.0
    if g and beat_mult != 1.0:
        notes.append(f"treating the song as {'double' if beat_mult == 2 else 'half'}-time to fit {g.label}")
    if g and not opts.bpm and not opts.tempo and max(rate, 1 / rate) > 1.25:  # past 10% a voice begins to sound worked on; at 30% it is a chipmunk, or asleep
        near = [x for _, x in sorted((abs(math.log(rate_for(current.bpm, o)[0])), o.label) for o in GENRES.values() if o.category == "Electronic" and o.name != g.name)][:3]
        notes.append(f"{g.label} makes this singer {abs(rate - 1):.0%} {'faster' if rate > 1 else 'slower'}, which can be heard; {', '.join(near)} suit this song's speed better")
    if opts.auto_key and g and intensity > 0 and not semitones and not vs:
        semitones = natural_key(rate, current.key_root)
        if semitones:
            notes.append(f"moved the singer and the band {'up' if semitones > 0 else 'down'} {abs(semitones)} semitone{'s' if abs(semitones) > 1 else ''} to go with the new speed")
    final = retime(current, rate, int(round(semitones)), beat_mult)
    notes.append(f"{original.bpm:.1f} BPM -> {final.bpm:.1f} BPM; key {original.key} -> {final.key}")

    # ---- stem levels
    gains = {"vocals": 1.0, "drums": 1.0, "bass": 1.0, "other": 1.0}
    if g and intensity > 0:
        gains["vocals"] = 1 + min(1.0, intensity) * (g.original_vocals - 1)
    if opts.remove_drums:
        gains["drums"] = 0.0
    gains.update({k: float(v) for k, v in opts.stems.items() if k in gains})
    for name, v in mode.stems.items():  # last: an instrumental has no singer, however loud she was set before
        gains[name] *= v
    kept_vocals = gains["vocals"]
    voice_opts = opts.voice if opts.voice and opts.voice.active else None
    if opts.voice and opts.voice.level != 1.0:
        gains["vocals"] *= opts.voice.level

    def revoice(vocals: np.ndarray, a: Analysis) -> np.ndarray:
        from . import voice as vc

        carrier = None
        if vc.PRESETS.get(voice_opts.preset, {}).get("effect") == "vocoder":
            carrier, _ = render_layers([Layer("supersaw", "X" * 16, notes="C", octave=3, length=1.2, follow_energy=False)],
                                       a, sr, vocals.shape[1])
        say(f"re-voicing the vocals: {vc.PRESETS.get(voice_opts.preset, {}).get('label', voice_opts.preset)}")
        notes.append(f"voice: {voice_opts.preset}" + (f", auto-tune {voice_opts.autotune:.0%}" if voice_opts.autotune else "")
                     + (f", harmony {voice_opts.harmony}" if voice_opts.harmony != "none" else ""))
        return vc.process(vocals, sr, a, voice_opts, carrier=carrier, progress=say)

    changed = [f"{k} {v:.0%}" for k, v in gains.items() if abs(v - 1) > 1e-3]
    if changed:
        notes.append("original stems: " + ", ".join(changed))

    club, plan, used = False, [], []
    if rebuild:
        style = g if g and intensity > 0 else Genre("custom", "", (0, 0), [], category="Custom")
        builds = opts.builds if opts.builds is not None else style.builds
        by_hand = {k for k in opts.stems if k in gains} | {k for k in mode.stems}
        mix, final, plan = remix.build(
            stems, sr, current, style, parts, rate=rate, beat_mult=beat_mult, semitones=semitones - off / 100, gains=gains,
            intensity=intensity if style is g else 1.0, builds=builds, intro=intro, outro=outro,
            voice=revoice if voice_opts else None, overlay=style is not g,
            words=lambda: [(p / sped, q / sped, w) for p, q, w in splitter.words_of(sung, sr, say)],
            closeness=min(1.0, max(0.0, opts.closeness)), timing=min(1.0, max(0.0, opts.timing)), fixed=frozenset(by_hand), palette=colours,
            title=opts.title, chorus=[(t - opts.start) / sped for t in opts.chorus if t >= opts.start], found_at=used, say=say, notes=notes)
        used = [t * sped + opts.start for t in used]
        if any(x.kind == "drop" for x in plan):
            club = True
            drops = [x for x in plan if x.kind == "drop"]
            notes.append("dance form: quiet verse, lifted chorus, build, drop, twice; bridge and repeats left out")
        if intro or outro:
            notes.append(f"DJ intro {intro} bars, outro {outro} bars, made from the song's own music")
    else:
        vocals, music = None, y
        if changed or voice_opts is not None:
            from .stems import separate

            stems = separate(y, sr, method=opts.separation, progress=say)
            off = palette.tuning(stems["other"] + stems["bass"], sr) if on_notes else 0.0
            if abs(off) >= 5:
                semitones -= off / 100
                notes.append(f"the recording is tuned {abs(off):.0f} cents {'sharp' if off > 0 else 'flat'}; moved it to match the voice")
            vocals = stems["vocals"] * gains["vocals"]
            music = sum(stems[k] * gains[k] for k in ("drums", "bass", "other"))
        if abs(rate - 1) > 1e-3 or abs(semitones) > 1e-3:
            say(f"time-stretching x{rate:.3f}" + (f", shifting {semitones:+g} semitones" if semitones else ""))
            music = fx.stretch_and_shift(music, sr, rate, semitones)
            if vocals is not None and gains["vocals"] > 0:
                vocals = fx.stretch_and_shift(vocals, sr, rate, semitones, formant=0 if semitones else None)
        mix = music
        if vocals is not None:
            vocals = fit_length(vocals, music.shape[1])
            if voice_opts and gains["vocals"] > 0:
                vocals = fit_length(revoice(vocals, final), music.shape[1])
            mix = music + vocals

    # ---- mash-up with a second song
    if opts.mashup is not None:
        mix = mix + _mashup(opts.mashup, sr, final, opts, mix, notes, say)

    # ---- genre colour
    if g and intensity > 0:
        say("applying the genre's sound")
        k = intensity
        if g.saturation:
            mix = fx.saturate(mix, 1 + 3 * g.saturation * k, mix=min(1.0, g.saturation * k))
        if any(g.eq):
            mix = fx.eq(mix, sr, *(v * k for v in g.eq))
        if g.bitcrush:
            mix = fx.bitcrush(mix, sr, bits=g.bitcrush, target_sr=22050)
        if g.lofi:
            mix = fx.vinyl(fx.bitcrush(mix, sr, bits=12), sr, amount=min(1.0, g.lofi * k))
        if g.lowpass_hz:
            mix = fx.lowpass(mix, sr, g.lowpass_hz, order=2)
        if g.width != 1.0:
            mix = fx.stereo_width(mix, 1 + (g.width - 1) * k)

    # finished the way dance records are, judged on the drops
    club = club and not (opts.reverse or mode.reverse)
    if club:  # their tone comes before the user's own effects and EQ, or it would undo them
        bars, easy = final.bars(), g.form == "tropical"
        spans = [(int(bars[x.start][0] * sr), int(bars[x.end - 1][-1] * sr)) for x in drops]
        mix = fx.club_width(mix, sr, np.concatenate([mix[:, i:j] for i, j in spans], axis=1))
        mix, _ = fx.match_tone(mix, sr, np.concatenate([mix[:, i:j] for i, j in spans], axis=1), 0.4 if easy else 0.5 if g.name in remix.PARTY else 0.75,
                               tone=fx.party_tone(remix.PARTY[g.name].bright) if g.name in remix.PARTY else fx.CLUB_TONE)

    for name, amount in effects:
        if amount <= 0:
            continue
        say(f"effect: {EFFECTS[name][0]} {amount:.0%}")
        mix = EFFECTS[name][1](mix, sr, final, amount)
    stutter = opts.stutter or mode.stutter
    if stutter:
        mix = fx.stutter(mix, sr, final.bars(), every=stutter)

    # ---- mix controls
    if any(opts.eq):
        mix = fx.eq(mix, sr, *opts.eq)
    mix = fx.cut_filters(mix, sr, opts.low_cut, opts.high_cut)
    if opts.width != 1.0:
        mix = fx.stereo_width(mix, opts.width)

    # ---- generative AI pass
    if opts.ai_backend:
        from .ai import render_with_ai

        prompt = opts.ai_prompt or (g.ai_prompt if g else "")
        if not prompt:
            raise ValueError("the AI pass needs a genre or an --ai-prompt describing the style")
        prompt = f"{prompt}, {final.bpm:.0f} bpm, key of {final.key}"
        say(f"generating an AI rendition ({opts.ai_backend}): {prompt}")
        ai_audio = render_with_ai(mix, sr, prompt, backend=opts.ai_backend, beats=final.beats, progress=say)
        ai_audio = fit_length(ai_audio, mix.shape[1])
        mix = opts.ai_mix * ai_audio * (_rms(mix) / _rms(ai_audio)) + (1 - opts.ai_mix) * mix
        notes.append(f"AI rendition mixed at {opts.ai_mix:.0%}")

    if opts.tape_stop or mode.tape_stop:
        mix = fx.tape_stop(mix, sr, 2 * _beat(final))
    if opts.reverse or mode.reverse:
        mix = fx.reverse(mix)

    say("mastering")
    mix = fx.fade(mix, sr, fade_in=opts.fade_in, fade_out=opts.fade_out)
    if club:
        out = fx.club_master(mix, sr, spans, drop_db=opts.loudness + (3.3 if easy else 4.8), strength=0)
    else:
        out = fx.master(mix, sr, target_rms_db=opts.loudness, glue=1.25 if rebuild else 2.0)  # a remix's own dynamics are deliberate
    length = out.shape[1] / sr
    sections = _map(plan, final, length)
    if opts.reverse or mode.reverse:
        sections = [{**s, "start": round(max(0.0, length - s["end"]), 2), "end": round(length - s["start"], 2)} for s in reversed(sections)]
    return TransformResult(audio=out, sr=sr, original=original, final=final, rate=rate, notes=notes, sections=sections, choruses=used,
                           vocals=float(kept_vocals), beat=beat_mult, semitones=float(semitones))


NAMES = {"intro": "Break", "verse": "Verse", "lift": "Lift", "build": "Build", "drop": "Drop", "end": "Ending", "ring": "Ending", "dj": "DJ mix"}


def _map(plan: list, final: Analysis, length: float) -> list[dict]:
    """The remix's sections with their times, for showing on a waveform."""
    bars, out = final.bars(), []
    for i, x in enumerate(plan):
        name = "Intro" if i == 0 and x.kind in ("", "intro") else NAMES.get(x.kind) or ("Quiet", "Light", "Groove", "Full")[min(3, x.level)]
        a, b = float(bars[x.start][0]), min(length, float(bars[min(x.end, len(bars)) - 1][-1]))
        if out and out[-1]["name"] == name and x.kind != "drop":
            out[-1]["end"] = round(b, 2)
        elif b > a:
            out.append({"name": name, "start": round(max(0.0, a), 2), "end": round(b, 2)})
    return out


def _ready_for_ai(opts: TransformOptions, g: Genre | None) -> None:
    """Say what is missing before the long work, not after it."""
    import importlib.util
    import os

    if not (opts.ai_prompt or (g and g.ai_prompt)):
        raise Mistake("The generative AI needs a style to play in. Pick one first, or switch it off (Generative AI).")
    if opts.ai_backend == "replicate" and not os.environ.get("REPLICATE_API_TOKEN"):
        raise Mistake("The generative AI needs a Replicate token. Add one in Settings, or switch it off (Generative AI).")
    if opts.ai_backend == "local" and not all(importlib.util.find_spec(m) for m in ("torch", "transformers")):
        raise Mistake("The local AI model is not part of this app. Choose Replicate cloud, or switch it off (Generative AI).")


def _mashup(other: np.ndarray, sr: int, final: Analysis, opts: TransformOptions, mix: np.ndarray,
            notes: list[str], say) -> np.ndarray:
    """Fit a second song to this one's tempo, key and downbeat, and return the chosen part of it."""
    say("mash-up: analysing the second song")
    b = analyze(other, sr, say)
    rate, mult = choose_rate(b.bpm, final.bpm, final.bpm)
    rate = final.bpm / (b.bpm * mult)  # exact, beyond choose_rate's safety clamp
    shift = _key_distance(b.key_root, b.mode, final.key_root, final.mode)
    part = opts.mashup_part
    if part != "full":
        from .stems import separate

        say(f"mash-up: separating the second song's {part}")
        s = separate(other, sr, method=opts.separation, progress=say)
        other = {"vocals": s["vocals"], "drums": s["drums"],
                 "instrumental": s["drums"] + s["bass"] + s["other"]}.get(part, other)
    say(f"mash-up: {b.bpm:.0f} -> {final.bpm:.0f} BPM, {shift:+d} semitones")
    # beat by beat, from the first downbeats: a band that speeds up a little must not slide away
    theirs, bars, b_bars = retime(b, 1.0, 0, mult).beats, final.bars(), retime(b, 1.0, 0, mult).bars()
    i = int(np.argmin(abs(theirs - b_bars[0][0]))) if b_bars else 0
    j = int(np.argmin(abs(final.beats - bars[0][0]))) if bars else 0
    lead = min(i, j)
    src, dst = theirs[i - lead :], final.beats[j - lead :]
    n = min(len(src), len(dst))
    src, dst = src[:n], dst[:n]
    inside = (src >= 0) & (src < other.shape[1] / sr - 0.05)
    voice = part == "vocals"
    if inside.sum() >= 8:
        src, dst = warp.time_map(src[inside], dst[inside], other.shape[1] / sr)
        other, offset = warp.warp(other, sr, src, dst, shift, keep_formants=voice, voice=voice), int(dst[0] * sr)
    else:
        other = fx.stretch_and_shift(other, sr, rate, shift, formant=0 if voice and shift else None)
        offset = int(((bars[0][0] if bars else 0) - (b_bars[0][0] / rate if b_bars else 0)) * sr)
    out = np.zeros_like(mix)
    if offset >= 0:
        k = min(out.shape[1] - offset, other.shape[1])
        if k > 0:
            out[:, offset : offset + k] = other[:, :k]
    else:
        k = min(out.shape[1], other.shape[1] + offset)
        if k > 0:
            out[:, :k] = other[:, -offset : -offset + k]
    notes.append(f"mash-up: second song's {part} ({b.bpm:.0f} BPM {b.key}) fitted to {final.bpm:.0f} BPM {final.key}")
    return out * (opts.mashup_level * 0.8 * _rms(mix) / _rms(out))
