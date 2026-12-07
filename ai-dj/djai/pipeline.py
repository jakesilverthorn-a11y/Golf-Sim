"""The transform pipeline: song in -> analysed -> re-timed -> re-styled -> mastered song out."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import effects as fx
from .analysis import Analysis, analyze, retime
from .audio import SR, fit_length
from .genres import Genre
from .instruments import Layer, bar_energy, render_layers

MAX_RATE_CHANGE = 1.35  # beyond this, automatic genre tempo changes start to sound processed


@dataclass
class TransformOptions:
    genre: Genre | None = None
    bpm: float | None = None  # exact target tempo
    tempo: float | None = None  # tempo multiplier, e.g. 1.1 = 10% faster
    semitones: float = 0.0  # key change
    add: list[Layer] = field(default_factory=list)  # extra instrument parts on top of the genre's
    remove_drums: bool = False
    effects: list[str] = field(default_factory=list)  # extra effects by name, see EXTRA_EFFECTS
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


def _dotted_eighth(a: Analysis) -> float:
    return 0.75 * 60.0 / max(a.bpm, 1)


EXTRA_EFFECTS: dict[str, Callable[[np.ndarray, int, Analysis], np.ndarray]] = {
    "reverb": lambda y, sr, a: fx.reverb(y, sr, size=2.2, mix=0.25),
    "echo": lambda y, sr, a: fx.delay(y, sr, _dotted_eighth(a), mix=0.3),
    "lofi": lambda y, sr, a: fx.vinyl(fx.lowpass(fx.bitcrush(y, sr, 11), sr, 5000), sr, 0.6),
    "telephone": lambda y, sr, a: fx.saturate(fx.bandpass(y, sr, 400, 3200), 3.0),
    "underwater": lambda y, sr, a: fx.lowpass(y, sr, 500),
    "bassboost": lambda y, sr, a: fx.eq(y, sr, low_db=6),
    "bright": lambda y, sr, a: fx.eq(y, sr, high_db=4),
    "distortion": lambda y, sr, a: fx.saturate(y, 4.0, 0.7),
    "wide": lambda y, sr, a: fx.stereo_width(y, 1.6),
    "pump": lambda y, sr, a: fx.sidechain(y, sr, a.beats, 0.6),
    "buildup": lambda y, sr, a: fx.filter_sweep(y, sr),
    "nightcore": lambda y, sr, a: y,  # handled as tempo + pitch below
}


def transform(y: np.ndarray, sr: int = SR, opts: TransformOptions | None = None,
              progress: Callable[[str], None] | None = None) -> TransformResult:
    opts = opts or TransformOptions()
    say = progress or (lambda msg: None)
    notes: list[str] = []
    g = opts.genre

    if opts.start or opts.end:
        y = y[:, int(opts.start * sr) : int(opts.end * sr) if opts.end else None]

    say("analysing tempo, key and chords")
    original = analyze(y, sr)

    # ---- tempo & key
    semitones = opts.semitones
    tempo = opts.tempo
    beat_mult = 1.0
    if "nightcore" in opts.effects:
        tempo = (tempo or 1.0) * 1.25
        semitones += 3
    if opts.bpm:
        rate = opts.bpm / original.bpm
        # if they asked for something near double/half, they probably mean the other pulse
        for m in (2.0, 0.5):
            if abs(math.log(opts.bpm / (original.bpm * m))) < abs(math.log(rate)) - 0.2:
                rate, beat_mult = opts.bpm / (original.bpm * m), m
    elif tempo:
        rate = tempo
    elif g:
        rate, beat_mult = choose_rate(original.bpm, *g.bpm_range)
    else:
        rate = 1.0
    if g and beat_mult != 1.0:
        notes.append(f"treating the song as {'double' if beat_mult == 2 else 'half'}-time to fit {g.name}")
    final = retime(original, rate, int(round(semitones)), beat_mult)
    notes.append(f"{original.bpm:.1f} BPM -> {final.bpm:.1f} BPM; key {original.key} -> {final.key}")

    # ---- prepare the original recording
    music = y
    if g or opts.remove_drums:
        drums_gain = 0.0 if opts.remove_drums else (g.original_drums if g else 1.0)
        if drums_gain < 0.99:
            say("separating drums from the rest of the song")
            harmonic, percussive = fx.split_harmonic_percussive(y)
            music = (g.original_music if g else 1.0) * harmonic + drums_gain * percussive
        if g and g.original_lowcut:
            music = fx.highpass(music, sr, g.original_lowcut, order=2)

    if abs(rate - 1) > 1e-3 or abs(semitones) > 1e-3:
        say(f"time-stretching x{rate:.3f}" + (f", shifting {semitones:+g} semitones" if semitones else ""))
        music = fx.stretch_and_shift(music, sr, rate, semitones)
    n = music.shape[1]

    # ---- new instrument parts
    layers = list(g.layers if g else []) + list(opts.add)
    mix = music
    kick_times = np.array([])
    if layers:
        say(f"playing {len(layers)} instrument parts: " + ", ".join(l.name for l in layers))
        energy = bar_energy(music, sr, final)
        parts, hits = render_layers(
            layers, final, sr, n,
            swing=g.swing if g else 0.0, shuffle=g.shuffle if g else 0.0,
            humanize=g.humanize if g else 0.0, energy=energy,
        )
        parts *= 10 ** ((g.instruments_db if g else 0.0) / 20)
        # level the new parts against the song so they sit in, not on top
        song_rms = np.sqrt(np.mean(music ** 2)) + 1e-9
        parts_rms = np.sqrt(np.mean(parts ** 2)) + 1e-9
        parts *= min(4.0, 1.1 * song_rms / parts_rms)
        kick_times = np.concatenate([hits.get(k, np.array([])) for k in ("kick", "kick808")])
        kick_times.sort()
        if g and g.sidechain and len(kick_times):
            music = fx.sidechain(music, sr, kick_times, depth=g.sidechain)
        mix = music + parts

    # ---- genre colour
    if g:
        say("applying the genre's sound")
        if g.saturation:
            mix = fx.saturate(mix, 1 + 3 * g.saturation, mix=g.saturation)
        if any(g.eq):
            mix = fx.eq(mix, sr, *g.eq)
        if g.lofi:
            mix = fx.vinyl(fx.bitcrush(mix, sr, bits=12), sr, amount=g.lofi)
        if g.lowpass_hz:
            mix = fx.lowpass(mix, sr, g.lowpass_hz, order=2)
        if g.delay:
            mix = fx.delay(mix, sr, _dotted_eighth(final), mix=g.delay)
        if g.reverb:
            mix = fx.reverb(mix, sr, size=1.8, mix=g.reverb)
        if g.width != 1.0:
            mix = fx.stereo_width(mix, g.width)

    for name in opts.effects:
        if name not in EXTRA_EFFECTS:
            raise ValueError(f"unknown effect '{name}'. Choose from: {', '.join(EXTRA_EFFECTS)}")
        if name != "nightcore":
            say(f"effect: {name}")
            mix = EXTRA_EFFECTS[name](mix, sr, final)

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
        a_rms = np.sqrt(np.mean(ai_audio ** 2)) + 1e-9
        m_rms = np.sqrt(np.mean(mix ** 2)) + 1e-9
        mix = opts.ai_mix * ai_audio * (m_rms / a_rms) + (1 - opts.ai_mix) * mix
        notes.append(f"AI rendition mixed at {opts.ai_mix:.0%}")

    say("mastering")
    mix = fx.fade(mix, sr, fade_in=0.01, fade_out=0.5)
    out = fx.master(mix, sr)
    return TransformResult(audio=out, sr=sr, original=original, final=final, rate=rate, notes=notes)
