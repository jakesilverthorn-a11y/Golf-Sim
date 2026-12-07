"""AI style designer: describe any style in words and Claude writes a genre preset for it.

"make it sound like a 1950s surf rock band", "sea shanty", "Bollywood dance", ... Claude
turns the description into the same preset format the built-in genres use (tempo range,
drum and instrument patterns, effects), which the DSP engine then plays. Needs an
Anthropic API key (ANTHROPIC_API_KEY) or a signed-in `ant auth login` profile.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from .genres import GENRES, Genre
from .instruments import VOICES

MODEL = "claude-opus-5-5"

Sound = Literal[tuple(sorted(VOICES))]  # type: ignore[valid-type]


class LayerSpec(BaseModel):
    sound: Sound
    pattern: str = Field(description="16 chars per bar (32/64 for multi-bar loops). X accent, x hit, - ghost, . rest")
    notes: str = Field(description="tonal voices only: cycles per hit. R root, 3, 5, 7, 8 octave, C chord, A arpeggio. Use R for drums")
    octave: int = Field(description="1 bass, 2 low, 3 mid, 4 high")
    gain_db: float = Field(description="-24 (quiet) to 0 (loud)")
    pan: float = Field(description="-1 left .. 1 right")
    length: float = Field(description="tonal note length in 16th steps")
    follow_energy: bool


class GenreSpec(BaseModel):
    name: str = Field(description="short lowercase slug, e.g. surfrock")
    description: str
    bpm_min: float
    bpm_max: float
    layers: list[LayerSpec]
    swing: float = Field(description="0..0.3, delays off-beat 16ths")
    shuffle: float = Field(description="0..0.3, delays off-beat 8ths")
    humanize: float = Field(description="0 machine-tight .. 1 loose live band")
    original_drums: float = Field(description="0..1 how much of the song's own drums to keep")
    original_music: float = Field(description="0..1 level of the song's vocals and chords")
    original_lowcut: float = Field(description="Hz, high-pass on the original to make room for new bass; 0 = off")
    eq_low_db: float
    eq_mid_db: float
    eq_high_db: float
    sidechain: float = Field(description="0..0.8 pumping")
    reverb: float = Field(description="0..0.4")
    delay: float = Field(description="0..0.3")
    saturation: float = Field(description="0..0.6")
    lofi: float = Field(description="0..0.8 vinyl/bitcrush")
    lowpass_hz: float = Field(description="0 = off")
    width: float = Field(description="0.8..1.5 stereo width")
    ai_prompt: str = Field(description="a MusicGen text prompt describing the style's instruments and feel")


def _examples() -> str:
    picks = [GENRES["country"], GENRES["edm"], GENRES["reggae"]]
    return "\n\n".join(json.dumps(g.to_dict(), indent=1) for g in picks)


SYSTEM = f"""You design genre presets for an AI DJ program that re-styles existing songs.

The engine analyses a song's beat grid and chords, keeps the song's vocals/melody, removes
some of its drums, and plays new synthesised instrument parts locked to the beat and to the
song's own chords. Your preset decides the tempo range, those parts and the mix effects.

Available instrument voices: {", ".join(sorted(VOICES))}.
Drum voices (ignore notes/octave): kick, snare, clap, rim, hat, openhat, shaker, tambourine, crash.
Tonal voices follow the song's chord for each bar.

Pattern syntax: one char per 16th note, 16 per bar; a 32- or 64-char pattern is a 2- or 4-bar loop.
'X' accent, 'x' hit, '-' ghost note, '.' rest. Step 0 is the downbeat; steps 4, 8, 12 are beats 2, 3, 4.

Write 4 to 8 layers that capture the style's signature rhythm and instrumentation with
these voices (pick the closest timbre: e.g. pluck/strum for guitars, organ for accordion,
lead for whistles or fiddle lines). Gains are relative: drums around -2..-8 dB, supporting
parts -10..-20 dB. Choose a bpm range typical for the style. Here are three built-in presets:

{_examples()}
"""


def design_genre(description: str, client=None) -> Genre:
    """Ask Claude for a genre preset matching a free-text style description."""
    import anthropic

    client = client or anthropic.Anthropic()
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Design a preset for this style: {description}"}],
        output_format=GenreSpec,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to design this style; try describing it differently")
    spec: GenreSpec | None = response.parsed_output
    if spec is None:
        raise RuntimeError(f"no preset returned (stop reason: {response.stop_reason})")
    return spec_to_genre(spec)


def _fix_pattern(p: str) -> str:
    p = "".join(c if c in "Xx-." else "." for c in p)
    if not p:
        return "." * 16
    return p + "." * (-len(p) % 16)


def spec_to_genre(spec: GenreSpec) -> Genre:
    d = spec.model_dump()
    lo, hi = sorted((d.pop("bpm_min"), d.pop("bpm_max")))
    d["bpm_range"] = (max(50.0, lo), min(200.0, hi))
    d["eq"] = (d.pop("eq_low_db"), d.pop("eq_mid_db"), d.pop("eq_high_db"))
    for layer in d["layers"]:
        layer["pattern"] = _fix_pattern(layer["pattern"])
        layer["notes"] = "".join(c for c in layer["notes"] if c in "R3578CA") or "R"
        layer["octave"] = min(5, max(0, layer["octave"]))
    d["sidechain"] = min(0.85, max(0.0, d["sidechain"]))
    return Genre.from_dict(d)
