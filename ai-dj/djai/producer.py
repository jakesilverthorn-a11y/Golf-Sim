"""AI producer: describe the remix you want in plain words, get every control set for you.

"slowed sad country version with a deep voice and some fiddle" ->
{genre: country, mode: slowed_reverb, voice: {preset: deeper}, add: [fiddle], ...}

The plan uses the same parameter names as the app's /api/transform request, so the UI can
fill its controls from it and you can still tweak anything before rendering.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from .genres import GENRES
from .instruments import VOICES
from .pipeline import EFFECTS, MODES
from .stylist import MODEL
from .voice import COLOURS, HARMONIES, PRESETS

GenreName = Literal[tuple(["none", *GENRES])]  # type: ignore[valid-type]
ModeName = Literal[tuple(MODES)]  # type: ignore[valid-type]
VoiceName = Literal[tuple(PRESETS)]  # type: ignore[valid-type]
Harmony = Literal[tuple(HARMONIES)]  # type: ignore[valid-type]
Colour = Literal[tuple(COLOURS)]  # type: ignore[valid-type]
Sound = Literal[tuple(sorted(VOICES))]  # type: ignore[valid-type]
EffectName = Literal[tuple(EFFECTS)]  # type: ignore[valid-type]


class VoicePlan(BaseModel):
    preset: VoiceName = "natural"
    pitch: float = Field(0, description="extra semitones on top of the preset, usually 0")
    autotune: float = Field(0, description="0 off .. 1 hard robotic")
    harmony: Harmony = "none"
    double: bool = False
    reverb: float = 0
    colour: Colour = "none"
    level: float = Field(1, description="0 removes vocals, 1 as recorded")


class StemPlan(BaseModel):
    vocals: float | None = Field(None, description="override vocal level (null = genre default)")
    drums: float | None = None
    bass: float | None = None
    other: float | None = None


class EffectPlan(BaseModel):
    name: EffectName
    amount: float = Field(0.5, description="0..1")


class RemixPlan(BaseModel):
    title: str = Field(description="a short fun name for this remix")
    explanation: str = Field(description="one or two sentences on what you set and why")
    genre: GenreName
    custom_style: str = Field("", description="only if no built-in genre fits: a description for the style designer")
    drums_from: GenreName = "none"
    instruments_from: GenreName = "none"
    mode: ModeName = "none"
    intensity: float = Field(1.0, description="0..1.5 how strongly the genre is applied")
    bpm: float | None = Field(None, description="exact tempo only if the user asked for one")
    tempo: float | None = Field(None, description="tempo multiplier (pitch kept), e.g. 1.1")
    pitch: float = Field(0, description="key change in semitones (tempo kept)")
    varispeed: float = Field(0, description="speed+pitch together in semitones; the remix types already include this")
    voice: VoicePlan
    stems: StemPlan
    add: list[Sound] = Field(default_factory=list, description="extra instruments to layer in")
    effects: list[EffectPlan] = Field(default_factory=list)
    builds: bool = False
    intro_bars: int = 0
    outro_bars: int = 0


def _catalogue() -> str:
    return json.dumps({
        "genres": {g.name: g.description for g in GENRES.values()},
        "remix_types": {k: m.description for k, m in MODES.items()},
        "voices": {k: v.get("label", k) for k, v in PRESETS.items()},
        "effects": {k: label for k, (label, _) in EFFECTS.items()},
        "instruments": sorted(VOICES),
    }, indent=1)


SYSTEM = f"""You are the producer inside a DJ remix app. The user describes the remix they want;
you choose settings from the app's catalogue below. Prefer built-in genres; combine two with
drums_from / instruments_from for mash-ups ("country trap" = genre country, drums_from trap).
Use remix types for slowed/sped-up/nightcore/vaporwave/8D/karaoke requests rather than effects.
Only set what the request implies; leave the rest at defaults. Keep effects to at most 4.
If the song's analysis is given, use it (e.g. don't speed a 170 BPM song up for drum & bass).

Catalogue:
{_catalogue()}"""


def plan_remix(request: str, analysis: dict | None = None, client=None) -> dict:
    """Ask Claude for a remix plan. Returns params in the app's /api/transform shape."""
    import anthropic

    client = client or anthropic.Anthropic()
    content = f"Remix request: {request}"
    if analysis:
        content += f"\nSong analysis: {json.dumps(analysis)}"
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        messages=[{"role": "user", "content": content}],
        output_format=RemixPlan,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request; try describing it differently")
    plan: RemixPlan | None = response.parsed_output
    if plan is None:
        raise RuntimeError(f"no plan returned (stop reason: {response.stop_reason})")
    return plan_to_params(plan)


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def plan_to_params(plan: RemixPlan) -> dict:
    """Validate and clamp a plan into transform parameters."""
    p: dict = {
        "title": plan.title,
        "explanation": plan.explanation,
        "genre": "" if plan.genre == "none" else plan.genre,
        "style": plan.custom_style.strip() if plan.genre == "none" else "",
        "drums_from": "" if plan.drums_from == "none" else plan.drums_from,
        "instruments_from": "" if plan.instruments_from == "none" else plan.instruments_from,
        "mode": plan.mode,
        "intensity": _clip(plan.intensity, 0, 1.5),
        "bpm": _clip(plan.bpm, 40, 200) if plan.bpm else None,
        "tempo": _clip(plan.tempo, 0.5, 2.0) if plan.tempo else None,
        "pitch": _clip(plan.pitch, -12, 12),
        "varispeed": _clip(plan.varispeed, -12, 12),
        "voice": {
            "preset": plan.voice.preset, "pitch": _clip(plan.voice.pitch, -12, 12) or None,
            "autotune": _clip(plan.voice.autotune, 0, 1), "harmony": plan.voice.harmony, "double": plan.voice.double,
            "reverb": _clip(plan.voice.reverb, 0, 1), "colour": plan.voice.colour, "level": _clip(plan.voice.level, 0, 2),
        },
        "stems": {k: _clip(v, 0, 2) for k, v in plan.stems.model_dump().items() if v is not None},
        "add": list(dict.fromkeys(plan.add))[:6],
        "fx": {e.name: _clip(e.amount, 0, 1) for e in plan.effects[:6]},
        "builds": plan.builds,
        "intro_bars": int(_clip(plan.intro_bars, 0, 32)),
        "outro_bars": int(_clip(plan.outro_bars, 0, 32)),
    }
    if p["drums_from"] == p["genre"]:
        p["drums_from"] = ""
    if p["instruments_from"] == p["genre"]:
        p["instruments_from"] = ""
    return p
