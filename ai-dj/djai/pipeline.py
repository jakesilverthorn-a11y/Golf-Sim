"""The transform pipeline: song in -> analysed -> split into stems -> re-timed -> re-styled -> mastered song out.

Order of work:
  1. analyse tempo, key and chords
  2. remix type (slowed + reverb, nightcore, karaoke ...) and speed/pitch "varispeed"
  3. tempo for the genre, key change
  4. split the song into vocals / drums / bass / other and set their levels
  5. time-stretch; the vocals get their own pass so they can be re-voiced (voice.py)
  6. play the genre's instrument parts (plus your own) on the song's beat and chords,
     with optional build-ups before drops
  7. optional mash-up with a second song, matched to this one's tempo and key
  8. genre sound, effects, mix controls, DJ intro/outro, AI rendition, mastering
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import effects as fx
from .analysis import Analysis, analyze, retime
from .audio import SR, fit_length
from .genres import Genre, fuse
from .genres import get as get_genre
from .instruments import Layer, bar_energy, render_layers, role, step_grid
from .voice import VoiceOptions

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
    "extended": Mode("Extended DJ mix", "Adds 8-bar drum intro and outro, so DJs can mix in and out.",
                     intro_bars=8, outro_bars=8),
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
    bpm: float | None = None  # exact target tempo
    tempo: float | None = None  # tempo multiplier, e.g. 1.1 = 10% faster (pitch stays)
    semitones: float = 0.0  # key change (tempo stays)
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
    voice: VoiceOptions | None = None
    stems: dict[str, float] = field(default_factory=dict)  # vocals/drums/bass/other gain overrides
    separation: str = "auto"  # auto | fast | demucs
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
    intro_bars: int = 0  # DJ drum intro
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

    def summary(self) -> dict:
        return {
            "original": self.original.summary(),
            "result": {"bpm": round(self.final.bpm, 1), "key": self.final.key, "duration_sec": round(self.audio.shape[1] / self.sr, 1)},
            "tempo_rate": round(self.rate, 3),
            "notes": self.notes,
        }


def choose_rate(bpm: float, lo: float, hi: float) -> tuple[float, float]:
    """Pick (rate, beat_mult) that brings `bpm` into [lo, hi] with the smallest stretch.

    beat_mult lets a 64 BPM ballad count as 128 (double time) instead of being sped up 2x.
    """
    best = (math.inf, 1.0, 1.0)
    for mult in (1.0, 2.0, 0.5):
        eff = bpm * mult
        target = min(max(eff, lo), hi)
        rate = target / eff
        cost = abs(math.log(rate)) + (0.0 if mult == 1.0 else 0.04)
        if cost < best[0]:
            best = (cost, rate, mult)
    _, rate, mult = best
    rate = min(max(rate, 1 / MAX_RATE_CHANGE), MAX_RATE_CHANGE)
    return rate, mult


def _resolve_genre(opts: TransformOptions) -> Genre | None:
    g = opts.genre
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


def _key_distance(src_root: int, src_mode: str, dst_root: int, dst_mode: str) -> int:
    """Semitones to move a song from one key to another (relative major/minor count as the same)."""
    rel = lambda r, m: r if m == "major" else (r + 3) % 12  # noqa: E731
    d = (rel(dst_root, dst_mode) - rel(src_root, src_mode)) % 12
    return d - 12 if d > 6 else d


def _bar_len(a: Analysis) -> float:
    return 4 * 60.0 / max(a.bpm, 1)


def _grid_analysis(a: Analysis, bars: int, chord_from: int) -> Analysis:
    """A steady beat grid of `bars` bars at the song's tempo, starting at t=0 (for intros/outros)."""
    beat = 60.0 / max(a.bpm, 1)
    beats = np.arange(bars * 4 + 1) * beat
    chord = a.chords[chord_from] if a.chords else None
    return Analysis(bpm=a.bpm, beats=beats, downbeat=0, key_root=a.key_root, mode=a.mode,
                    chords=[chord] * bars if chord else [], duration=beats[-1])


DEFAULT_DJ_KIT = [
    Layer("kick", "X...X...X...X...", follow_energy=False),
    Layer("openhat", "..x...x...x...x.", gain_db=-12, follow_energy=False),
    Layer("clap", "....x.......x...", gain_db=-8, follow_energy=False),
]


def _dj_section(a: Analysis, g: Genre | None, bars: int, sr: int, level: float, chord_from: int) -> np.ndarray:
    kit = [replace(l, follow_energy=False, bars=None) for l in (g.layers if g else []) if role(l.sound) == "drums" and l.sound != "crash"]
    kit = kit or DEFAULT_DJ_KIT
    grid = _grid_analysis(a, bars, chord_from)
    n = int(grid.duration * sr)
    out, _ = render_layers(kit, grid, sr, n, swing=g.swing if g else 0.0, shuffle=g.shuffle if g else 0.0)
    rms = np.sqrt(np.mean(out ** 2)) + 1e-9
    return out * (level / rms)


def _build_layers(energy: np.ndarray, n_bars: int) -> list[Layer]:
    """Build-ups: in the bar before each big jump in energy, a snare roll + riser, then an impact."""
    drops = [i for i in range(1, min(len(energy), n_bars)) if energy[i] >= 0.6 and energy[i] - energy[i - 1] >= 0.25]
    drops = [d for k, d in enumerate(drops) if k == 0 or d - drops[k - 1] >= 8]  # at most one per 8 bars
    if not drops:
        return []
    pre = [d - 1 for d in drops]
    return [
        Layer("snareroll", "x...x...x.x.xxxx", gain_db=-10, follow_energy=False, bars=pre, name="build_roll"),
        Layer("riser", "x...............", length=16, gain_db=-12, follow_energy=False, bars=pre, name="build_riser"),
        Layer("impact", "X...............", gain_db=-8, follow_energy=False, bars=drops, name="build_impact"),
    ]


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

    if opts.start or opts.end:
        y = y[:, int(opts.start * sr) : int(opts.end * sr) if opts.end else None]

    say("analysing tempo, key and chords")
    original = analyze(y, sr)

    # ---- speed + pitch together (turntable style). Whole semitones so chords stay in tune.
    vs = int(round(opts.varispeed or mode.varispeed))
    current = original
    if vs:
        speed = 2 ** (vs / 12)
        say(f"varispeed {speed:.3f}x ({vs:+d} semitones)")
        y = fx.varispeed(y, sr, speed)
        current = retime(original, speed, vs)
        notes.append(f"{mode.label if mode.varispeed else 'varispeed'}: {speed:.2f}x speed, {vs:+d} semitones")

    # ---- tempo & key
    semitones = opts.semitones
    beat_mult = 1.0
    if opts.bpm:
        rate = opts.bpm / current.bpm
        # if they asked for something near double/half, they probably mean the other pulse
        for m in (2.0, 0.5):
            if abs(math.log(opts.bpm / (current.bpm * m))) < abs(math.log(rate)) - 0.2:
                rate, beat_mult = opts.bpm / (current.bpm * m), m
    elif opts.tempo:
        rate = opts.tempo
    elif g and not vs and intensity > 0:
        rate, beat_mult = choose_rate(current.bpm, *g.bpm_range)
    else:
        rate = 1.0
    if g and beat_mult != 1.0:
        notes.append(f"treating the song as {'double' if beat_mult == 2 else 'half'}-time to fit {g.label}")
    final = retime(current, rate, int(round(semitones)), beat_mult)
    notes.append(f"{original.bpm:.1f} BPM -> {final.bpm:.1f} BPM; key {original.key} -> {final.key}")

    # ---- stem levels
    gains = {"vocals": 1.0, "drums": 1.0, "bass": 1.0, "other": 1.0}
    if g and intensity > 0:
        k = min(1.0, intensity)
        gains["drums"] = 1 + k * (g.original_drums - 1)
        gains["other"] = gains["bass"] = 1 + k * (g.original_music - 1)
        gains["vocals"] = 1 + k * (g.original_vocals - 1)
    if opts.remove_drums:
        gains["drums"] = 0.0
    for name, v in mode.stems.items():
        gains[name] *= v
    gains.update({k: float(v) for k, v in opts.stems.items() if k in gains})
    voice_opts = opts.voice if opts.voice and opts.voice.active else None
    if opts.voice and opts.voice.level != 1.0:
        gains["vocals"] *= opts.voice.level
    lowcut = g.original_lowcut * min(1.0, intensity) if g else 0.0

    need_split = any(abs(v - 1) > 1e-3 for v in gains.values()) or voice_opts is not None
    stretch = abs(rate - 1) > 1e-3 or abs(semitones) > 1e-3
    if need_split:
        from .stems import separate

        say("separating vocals, drums, bass and other instruments")
        stems = separate(y, sr, method=opts.separation, progress=say)
        changed = [f"{k} {v:.0%}" for k, v in gains.items() if abs(v - 1) > 1e-3]
        if changed:
            notes.append("original stems: " + ", ".join(changed))
        vocals = stems["vocals"] * gains["vocals"]
        music = sum(stems[k] * gains[k] for k in ("drums", "bass", "other"))
    else:
        vocals, music = None, y

    if lowcut:
        music = fx.highpass(music, sr, lowcut, order=2)
    if stretch:
        say(f"time-stretching x{rate:.3f}" + (f", shifting {semitones:+g} semitones" if semitones else ""))
        music = fx.stretch_and_shift(music, sr, rate, semitones)
        if vocals is not None and gains["vocals"] > 0:
            vocals = fx.stretch_and_shift(vocals, sr, rate, semitones, formant=0 if semitones else None)
    n = music.shape[1]
    if vocals is not None:
        vocals = fit_length(vocals, n)

    # ---- new voice
    if voice_opts and vocals is not None and gains["vocals"] > 0:
        from . import voice as vc

        carrier = None
        if vc.PRESETS.get(voice_opts.preset, {}).get("effect") == "vocoder":
            carrier, _ = render_layers([Layer("supersaw", "X" * 16, notes="C", octave=3, length=1.2, follow_energy=False)],
                                       final, sr, n)
        say(f"re-voicing the vocals: {vc.PRESETS.get(voice_opts.preset, {}).get('label', voice_opts.preset)}")
        vocals = vc.process(vocals, sr, final, voice_opts, carrier=carrier, progress=say)
        notes.append(f"voice: {voice_opts.preset}" + (f", auto-tune {voice_opts.autotune:.0%}" if voice_opts.autotune else "")
                     + (f", harmony {voice_opts.harmony}" if voice_opts.harmony != "none" else ""))

    # ---- new instrument parts
    layers = (list(g.layers) if g and intensity > 0 else []) + list(opts.add)
    if g is None and opts.layers:  # parts built from scratch, no genre
        layers += list(opts.layers)
    energy = bar_energy(music if vocals is None else music + vocals, sr, final)
    if (opts.builds if opts.builds is not None else bool(g and g.builds)) and layers:
        builds = _build_layers(energy, len(final.bars()))
        if builds:
            notes.append(f"build-ups before {len(builds[-1].bars)} drop(s)")
        layers += builds
    parts = np.zeros_like(music)
    if layers:
        say(f"playing {len(layers)} instrument parts: " + ", ".join(dict.fromkeys(l.name for l in layers)))
        parts, hits = render_layers(
            layers, final, sr, n,
            swing=g.swing if g else 0.0, shuffle=g.shuffle if g else 0.0,
            humanize=g.humanize if g else 0.0, energy=energy,
        )
        parts *= 10 ** ((g.instruments_db if g else 0.0) / 20)
        # level the new parts against the song so they sit in, not on top
        ref = music if vocals is None else music + vocals
        parts *= min(4.0, 1.1 * _rms(ref) / _rms(parts)) * (intensity if g else 1.0)
        kick_times = np.sort(np.concatenate([hits.get(k, np.array([])) for k in ("kick", "kick808", "hardkick")]))
        if g and g.sidechain and len(kick_times):
            music = fx.sidechain(music, sr, kick_times, depth=min(0.9, g.sidechain * intensity))

    mix = music + parts + (vocals if vocals is not None else 0)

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
        if g.delay:
            mix = fx.delay(mix, sr, _dotted_eighth(final), mix=min(0.6, g.delay * k))
        if g.reverb:
            mix = fx.reverb(mix, sr, size=1.8, mix=min(0.6, g.reverb * k))
        if g.width != 1.0:
            mix = fx.stereo_width(mix, 1 + (g.width - 1) * k)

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

    # ---- DJ intro / outro: drums-only bars, phrase-aligned with the song's downbeats
    intro, outro = opts.intro_bars or mode.intro_bars, opts.outro_bars or mode.outro_bars
    if (intro or outro) and final.bars():
        level = 0.9 * _rms(mix)
        bars = final.bars()
        if intro:
            say(f"adding a {intro}-bar DJ intro")
            sec = _dj_section(final, g, intro, sr, level, 0)
            first = int(bars[0][0] * sr)  # song's first downbeat lands right after the intro
            pad = max(0, sec.shape[1] - first)
            head = np.zeros((2, pad + mix.shape[1]), dtype=np.float32)
            head[:, pad:] = mix
            start = pad + first - sec.shape[1]
            head[:, start : start + sec.shape[1]] += sec * np.linspace(0.3, 1, sec.shape[1])
            mix = head
        if outro:
            say(f"adding a {outro}-bar DJ outro")
            sec = _dj_section(final, g, outro, sr, level, len(final.chords) - 1 if final.chords else 0)
            shift = mix.shape[1] - n  # samples added at the front by the intro
            last = int(bars[-1][-1] * sr) + shift  # end of the song's last full bar
            tail = np.zeros((2, last + sec.shape[1]), dtype=np.float32)
            keep = min(mix.shape[1], tail.shape[1])
            tail[:, :keep] = mix[:, :keep]
            fade_len = min(int(2 * _bar_len(final) * sr), tail.shape[1] - last)
            tail[:, last:] *= np.concatenate([np.linspace(1, 0, fade_len), np.zeros(tail.shape[1] - last - fade_len)])
            tail[:, last:] += sec * np.linspace(1, 0.4, sec.shape[1])
            mix = tail
        notes.append(f"DJ intro {intro} bars, outro {outro} bars")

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
    out = fx.master(mix, sr, target_rms_db=opts.loudness)
    return TransformResult(audio=out, sr=sr, original=original, final=final, rate=rate, notes=notes)


def _mashup(other: np.ndarray, sr: int, final: Analysis, opts: TransformOptions, mix: np.ndarray,
            notes: list[str], say) -> np.ndarray:
    """Fit a second song to this one's tempo, key and downbeat, and return the chosen part of it."""
    say("mash-up: analysing the second song")
    b = analyze(other, sr)
    rate, mult = choose_rate(b.bpm, final.bpm, final.bpm)
    rate = final.bpm / (b.bpm * mult)  # exact, beyond choose_rate's safety clamp
    shift = _key_distance(b.key_root, b.mode, final.key_root, final.mode)
    part = opts.mashup_part
    if part != "full":
        from .stems import separate

        say(f"mash-up: separating the second song's {part}")
        s = separate(other, sr, method=opts.separation)
        other = {"vocals": s["vocals"], "drums": s["drums"],
                 "instrumental": s["drums"] + s["bass"] + s["other"]}.get(part, other)
    say(f"mash-up: {b.bpm:.0f} -> {final.bpm:.0f} BPM, {shift:+d} semitones")
    other = fx.stretch_and_shift(other, sr, rate, shift, formant=0 if part == "vocals" and shift else None)
    b2 = retime(b, rate, shift, mult)
    # line up first downbeats
    a_bars, b_bars = final.bars(), b2.bars()
    offset = int(((a_bars[0][0] if a_bars else 0) - (b_bars[0][0] if b_bars else 0)) * sr)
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
