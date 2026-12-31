"""What the new parts should sound like for one particular song: which instruments play the drop, on which
rhythm, and how sharp or flat they have to be to agree with the recording."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import librosa
import numpy as np

from . import models
from .casts import Cast, cast_of
from .instruments import render_note

# Lines of the instrument recognizer (CED-tiny, AudioSet's 527 sounds) that speak for each family.
HEARD = {
    "acoustic guitar": {143: 1.0, 146: 0.8},
    "electric guitar": {141: 1.0},
    "slide guitar": {144: 1.0},
    "banjo": {147: 1.0, 149: 0.8, 151: 0.8},
    "piano": {153: 1.0, 152: 0.8},
    "electric piano": {154: 1.0},
    "organ": {155: 1.0, 156: 1.0, 157: 1.0, 209: 1.0},
    "strings": {184: 1.0, 189: 1.0, 190: 1.0, 191: 1.0, 193: 1.0},
    "brass": {185: 1.0, 186: 1.0, 187: 1.0, 188: 1.0, 197: 1.0},
    "flute": {196: 1.0, 198: 1.0},
    "bells": {180: 1.0, 181: 1.0, 182: 1.0, 183: 1.0},
    "synth": {158: 1.0},
}
GUITAR = 140  # "guitar", without saying which
ALIKE = ({"acoustic guitar", "electric guitar", "slide guitar", "banjo"}, {"piano", "electric piano"})
SURE, HINT = 0.08, 0.05  # on 60 tagged recordings, calls above this were nearly always right, and below it mostly noise


@dataclass(frozen=True)
class Kit:
    """How one family of instruments plays a drop. Gains are dB next to the big saws at the same loudness."""
    lead: tuple[tuple[str, int, float], ...]  # (sound, semitones up, gain), doubling the tune
    chords: tuple[str, int, float]  # (sound, octave, gain), hitting the drop's rhythm
    texture: tuple[str, str, str, int, float]  # (sound, pattern, notes, octave, gain), running underneath
    ring: str  # plays the last chord


ROLL, EIGHTHS = "x.xxx.xxx.xxx.xx", "x.x.x.x.x.x.x.x."
KITS = {
    "acoustic guitar": Kit((("guitar", 0, 0), ("banjo", 0, -5)), ("strum", 3, 0), ("banjo", ROLL, "A", 4, -9), "strum"),
    "electric guitar": Kit((("guitar", 0, 1), ("guitar", 12, -5)), ("power", 2, -3), ("guitar", "..x..x.x..x..x.x", "A", 4, -9), "guitar"),
    "slide guitar": Kit((("guitar", 0, 0), ("fiddle", 0, -3)), ("strum", 3, -1), ("guitar", "x..x..x.x..x..x.", "A", 4, -9), "guitar"),
    "banjo": Kit((("banjo", 0, 0), ("fiddle", 0, -4)), ("strum", 3, 0), ("banjo", ROLL, "A", 4, -7), "strum"),
    "piano": Kit((("piano", 0, 1), ("piano", 12, -3)), ("piano", 3, 0), ("piano", EIGHTHS, "A", 5, -12), "piano"),
    "electric piano": Kit((("rhodes", 0, 0), ("vibes", 12, -5)), ("rhodes", 3, 0), ("rhodes", "x..x..x.x..x..x.", "A", 4, -10), "rhodes"),
    "organ": Kit((("organ", 0, -2), ("softlead", 0, -1)), ("organ", 3, -2), ("organ", "..x...x...x...x.", "C", 4, -11), "organ"),
    "strings": Kit((("strings", 0, 4), ("strings", 12, 1), ("fiddle", 0, -2), ("pluck", 0, -4)), ("strings", 3, 3), ("fiddle", EIGHTHS, "A", 5, -8), "strings"),
    "brass": Kit((("brass", 0, 0), ("brass", -12, -5)), ("brass", 3, -1), ("brass", "......x.......xx", "C", 4, -9), "brass"),
    "flute": Kit((("flute", 0, 0), ("softlead", 0, -3)), ("softlead", 3, -2), ("flute", EIGHTHS, "A", 5, -13), "warmpiano"),
    "bells": Kit((("bell", 0, -3), ("marimba", 0, 0)), ("marimba", 3, 0), ("marimba", ROLL, "A", 5, -10), "bell"),
    "synth": Kit((("softlead", 0, 0), ("chip", 12, -10)), ("supersaw", 3, 0), ("lead", ROLL, "A", 5, -14), "pad"),
}
FAMILIES = tuple(KITS)

# Rhythms for lead, chords and crowd to share. The first is the classic; all of them end by leaning into the next bar.
RHYTHMS = ("X..X..X..X..X.X.", "X..X..X.X..X..X.", "X...X..X..X.X.X.", "X.X..X..X.X..X..", "X..X.X..X..X..X.")


@dataclass(frozen=True)
class Palette:
    main: str | None = None  # a key of KITS, or None for the style's own sounds
    second: str | None = None  # joins in for the last drop
    rhythm: str = RHYTHMS[0]
    voiced: bool = True  # False: the style's own sounds and first rhythm, whatever the song
    cast: int = 0  # which of the style's line-ups plays the drop, see casts.pick
    take: int = 0  # how many line-ups further round than the one that suits the song
    heard: tuple[tuple[str, float], ...] = ()  # everything the recognizer said about the song
    made: Cast | None = None  # that line-up made to fit this song, see casts.tailor
    guest: str | None = None  # the instrument of it to introduce before the drop
    riff: str = ""  # the tune's rhythm in the drop, "" for the style's own
    front: bool = False  # True: asked for by name, so it leads the drop instead of colouring it

    @property
    def kit(self) -> Kit | None:
        return KITS.get(self.main)

    @property
    def joins(self) -> Kit | None:
        return KITS.get(self.second)

    def band(self, genre: str) -> Cast | None:
        return self.made or cast_of(genre, self.cast)

    def describe(self) -> str:
        return f"{self.main} {'up front' if self.front else 'behind the style'}" + (f", {self.second} joining for the last drop" if self.second else "")


def rank(p: np.ndarray) -> dict[str, float]:
    """The recognizer's 527 numbers -> how much each family is heard."""
    out = {name: max(w * float(p[i]) for i, w in lines.items()) for name, lines in HEARD.items()}
    likely = max(("acoustic guitar", "electric guitar", "slide guitar"), key=out.get)
    out[likely] = max(out[likely], 0.5 * float(p[GUITAR]))
    if out["electric piano"] < 1.2 * out["piano"]:
        out["electric piano"] = 0.0
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def choose(heard: dict[str, float]) -> tuple[str | None, str | None]:
    """(main instrument, a different one to join it), either None when not sure enough."""
    names = list(heard)
    if not names or heard[names[0]] < SURE:
        return None, None
    main = names[0]
    kin = next((k for k in ALIKE if main in k), {main})
    second = next((x for x in names[1:] if x not in kin and heard[x] >= max(HINT, 0.15 * heard[main])), None)
    return main, second


def listen(band: np.ndarray, sr: int, say=lambda m: None) -> dict[str, float]:
    """Which instruments play in the song, from its separated band. Empty without the neural models."""
    if not models.runtime_available():
        return {}
    y = librosa.resample(band.mean(axis=0), orig_sr=sr, target_sr=16000)
    size = 160000
    parts = [y[i : i + size] for i in range(0, max(1, len(y) - size + 1), size)]
    level = [float(np.sqrt(np.mean(x**2))) for x in parts]
    parts = [np.pad(x, (0, size - len(x))) for x, l in zip(parts, level) if l > 0.4 * max(level) and l > 1e-4]
    if not parts:
        return {}
    try:
        net = models.session("instruments", say)
    except Exception as e:  # offline the first time: a remix with the style's own sounds beats no remix
        say(f"couldn't get the instrument recognizer ({type(e).__name__}); using the style's own sounds")
        return {}
    top = float(np.abs(y).max()) + 1e-9
    p = np.stack([net.run(None, {"waveform": (x / top)[None].astype(np.float32)})[0][0] for x in parts])
    if p.min() < 0 or p.max() > 1:
        p = 1 / (1 + np.exp(-p))
    return rank(np.sort(p, axis=0)[-max(1, len(p) // 2) :].mean(axis=0))  # the half of the song where it plays


def tuning(y: np.ndarray, sr: int) -> float:
    """How many cents sharp (or flat, negative) the recording is. 0 when it can't be told."""
    x = librosa.resample(y.mean(axis=0), orig_sr=sr, target_sr=22050)
    if len(x) < 22050 or np.abs(x).max() < 1e-4:
        return 0.0
    freqs, mags = librosa.piptrack(y=x, sr=22050, n_fft=8192, hop_length=4096, fmin=100, fmax=1500)
    if not (mags > 0).any():
        return 0.0
    keep = mags > np.percentile(mags[mags > 0], 80)
    around = np.exp(2j * np.pi * (69 + 12 * np.log2(freqs[keep] / 440)))
    z = np.sum(mags[keep] * around) / mags[keep].sum()
    return float(100 * np.angle(z) / (2 * np.pi)) if abs(z) > 0.6 else 0.0


def pick_rhythm(tune: list[list[tuple]], choices: tuple[str, ...] = RHYTHMS, groove: tuple[float, ...] = (), number: int | None = None) -> str:
    """The drop rhythm closest to how the chorus is sung, and to the recording's own groove if that is given.
    tune: bars of (step, steps long, midi). number: any number that belongs to the song; where several fit about
    equally well it decides, so that not every song ends up with the same one."""
    weight = np.zeros(16)
    for bar in tune:
        for at, length, _ in bar:
            weight[int(at) % 16] += min(length, 4)
    if not weight.any() and number is None:
        return choices[0]
    weight /= weight.sum() or 1.0
    if len(groove) == 16 and sum(groove) > 0:
        weight = 0.65 * weight + 0.35 * np.array(groove) / sum(groove)

    def fit(r: str) -> float:
        on = np.array([c != "." for c in r])
        return float(weight[on].mean() - weight[~on].mean())
    if number is not None:
        best = max(fit(r) for r in choices)
        good = [r for r in choices if fit(r) >= best - 0.02]
        return good[number % len(good)]
    return max(choices, key=lambda r: fit(r) + (0.004 if r == choices[0] else 0))


@lru_cache(maxsize=None)
def match_gain(sound: str, like: str) -> float:
    """What to multiply `sound` by to be as loud as `like` over a short note: every synth voice has its own level."""
    def loud(s: str) -> float:
        x = render_note(s, 44100, (440.0,), 0.3)[:, : int(0.35 * 44100)]
        return float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    return min(loud(like) / loud(sound), 3.0)  # a banjo is all attack: matching its average would make spikes
