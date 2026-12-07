"""Genre presets: the recipe for turning any song into a given style.

A preset says what tempo the style lives at, how much of the original drums to keep,
which new instrument parts to play on top (locked to the song's beat and chords), and
which effects give it the right sound. Presets are plain data, so the AI style designer
(see stylist.py) can produce new ones from a text description.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .instruments import Layer


@dataclass
class Genre:
    name: str
    description: str
    bpm_range: tuple[float, float]
    layers: list[Layer]
    swing: float = 0.0
    shuffle: float = 0.0
    humanize: float = 0.0
    original_drums: float = 0.5  # gain on the song's own percussion (0 = remove)
    original_music: float = 1.0  # gain on the song's own vocals/chords
    original_lowcut: float = 0.0  # high-pass the original (Hz) to make room for new bass
    instruments_db: float = 0.0  # overall level of the new parts
    eq: tuple[float, float, float] = (0.0, 0.0, 0.0)  # low / mid / high dB on the final mix
    sidechain: float = 0.0  # pumping depth (0..0.9) keyed from the kick
    reverb: float = 0.0
    delay: float = 0.0  # mix of a dotted-eighth echo
    saturation: float = 0.0
    lofi: float = 0.0  # vinyl + bitcrush amount
    lowpass_hz: float = 0.0
    width: float = 1.0
    ai_prompt: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Genre":
        d = dict(d)
        d["layers"] = [Layer(**{k: v for k, v in layer.items() if k in Layer.__dataclass_fields__}) for layer in d.get("layers", [])]
        d["bpm_range"] = tuple(d.get("bpm_range", (90, 130)))
        d["eq"] = tuple(d.get("eq", (0, 0, 0)))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


FOUR_ON_FLOOR = "X...X...X...X..."
BACKBEAT = "....X.......X..."
OFFBEAT_8 = "..x...x...x...x."
EIGHTHS = "x.x.x.x.x.x.x.x."
SIXTEENTHS = "xxxxxxxxxxxxxxxx"

GENRES: dict[str, Genre] = {}


def _add(g: Genre) -> None:
    GENRES[g.name] = g


_add(Genre(
    name="edm",
    description="Big-room / festival EDM: four-on-the-floor kick, pumping sidechain, supersaw stabs, rolling bass.",
    bpm_range=(124, 130),
    original_drums=0.25, original_lowcut=140, sidechain=0.55, reverb=0.12, width=1.3, eq=(2.5, -1, 2),
    layers=[
        Layer("kick", FOUR_ON_FLOOR, gain_db=-1, follow_energy=True),
        Layer("clap", BACKBEAT, gain_db=-6),
        Layer("openhat", OFFBEAT_8, gain_db=-12, pan=0.15),
        Layer("hat", "x.x.x.x.x.x.x.x.", gain_db=-16, pan=-0.2),
        Layer("bass", ".xxx.xxx.xxx.xxx", notes="R", octave=1, gain_db=-5, length=0.9),
        Layer("supersaw", "x.....x.....x...", notes="C", octave=4, gain_db=-11, length=1.5),
        Layer("crash", "X" + "." * 63, gain_db=-14),
    ],
    ai_prompt="energetic festival EDM, big room house, four on the floor kick, sidechained supersaw chords, punchy bass, euphoric drop",
    tags=["electronic", "dance"],
))

_add(Genre(
    name="house",
    description="Classic/deep house: steady kick, shuffled hats, organ stabs and a groovy bass.",
    bpm_range=(118, 125),
    swing=0.12, original_drums=0.3, original_lowcut=120, sidechain=0.35, reverb=0.15, eq=(1.5, 0, 1),
    layers=[
        Layer("kick", FOUR_ON_FLOOR, gain_db=-2),
        Layer("clap", BACKBEAT, gain_db=-7),
        Layer("openhat", OFFBEAT_8, gain_db=-13),
        Layer("shaker", SIXTEENTHS, gain_db=-20),
        Layer("bass", "x..x..x...x..x..", notes="R8R5", octave=1, gain_db=-6, length=1.5),
        Layer("organ", "...x.....x.x....", notes="C", octave=4, gain_db=-12, length=1.2),
    ],
    ai_prompt="deep house, warm groovy bassline, shuffled hi-hats, organ stabs, soulful, club",
    tags=["electronic", "dance"],
))

_add(Genre(
    name="country",
    description="Modern country: boom-chick bass, acoustic strums, banjo rolls, train-beat snare and a little twang.",
    bpm_range=(88, 118),
    shuffle=0.08, humanize=1.0, original_drums=0.35, original_lowcut=100, reverb=0.18, eq=(0.5, 1.0, 1.5),
    layers=[
        Layer("kick", "X.......X.......", gain_db=-5),
        Layer("snare", "....x.......x...", gain_db=-9),
        Layer("rim", "..-...-...-...-.", gain_db=-18),
        Layer("tambourine", "x.x.x.x.x.x.x.x.", gain_db=-22, pan=0.4),
        Layer("upright", "x.......x.......", notes="R5", octave=1, gain_db=-3, length=6),
        Layer("strum", "x...x.x.x...x.x.", notes="C", octave=3, gain_db=-9, pan=-0.35, length=3),
        Layer("banjo", "x.xx.xx.x.xx.xx.", notes="AAAAAAAAAA", octave=3, gain_db=-17, pan=0.45, length=2),
    ],
    ai_prompt="modern country song, acoustic guitar strumming, banjo, pedal steel, upright bass, train beat drums, nashville, warm",
    tags=["acoustic", "americana"],
))

_add(Genre(
    name="hiphop",
    description="Boom-bap hip-hop: swung drums, deep sub on the kick, mellow keys.",
    bpm_range=(84, 96),
    swing=0.18, humanize=0.6, original_drums=0.2, original_lowcut=120, saturation=0.3, reverb=0.08, eq=(2, -1, 0),
    layers=[
        Layer("kick", "X......x..X.....", gain_db=-2),
        Layer("snare", "....X.......X...", gain_db=-5),
        Layer("hat", "x.x.x.x.x.x.x.xx", gain_db=-14, pan=0.2),
        Layer("sub", "X......x..X.....", notes="R", octave=1, gain_db=-5, length=3),
        Layer("rhodes", "x...............x.........x.....", notes="C", octave=3, gain_db=-12, length=12),
    ],
    ai_prompt="90s boom bap hip hop beat, dusty drums, deep bass, mellow rhodes, vinyl sample feel",
    tags=["urban"],
))

_add(Genre(
    name="trap",
    description="Trap: half-time snare, rolling hats, booming 808s that follow the chords.",
    bpm_range=(130, 150),
    original_drums=0.15, original_lowcut=150, saturation=0.2, reverb=0.1, eq=(3, -1, 1.5), width=1.2,
    layers=[
        Layer("kick808", "X.........X.....X.....X...X.....", notes="R", octave=1, gain_db=-3, length=6),
        Layer("snare", "........X...............X.......", gain_db=-5),
        Layer("clap", "........X...............X.......", gain_db=-9),
        Layer("hat", "x.x.x.x.x.x.xxx.x.x.x.x.xxxxx.x.", gain_db=-13, pan=0.15),
        Layer("pad", "x...............................", notes="C", octave=3, gain_db=-16, length=32),
    ],
    ai_prompt="dark trap beat, booming 808 bass, fast rolling hi-hats, half-time snare, atmospheric pads",
    tags=["urban"],
))

_add(Genre(
    name="lofi",
    description="Lo-fi chill: slowed, swung, warm and dusty with vinyl crackle and soft keys.",
    bpm_range=(70, 88),
    swing=0.22, humanize=1.0, original_drums=0.25, original_music=0.85, lofi=0.6, lowpass_hz=5500, reverb=0.2, eq=(1, 0, -3),
    instruments_db=-2,
    layers=[
        Layer("kick", "X.........X.....", gain_db=-5),
        Layer("rim", "....X.......X...", gain_db=-10),
        Layer("hat", "x.x.x.x.x.x.x.x.", gain_db=-19, pan=0.25),
        Layer("rhodes", "x.......x.......", notes="CC", octave=3, gain_db=-12, length=8),
        Layer("sub", "x.......x.......", notes="R", octave=1, gain_db=-9, length=7),
    ],
    ai_prompt="lofi hip hop, chill study beats, dusty vinyl crackle, warm rhodes chords, soft swung drums, mellow",
    tags=["chill"],
))

_add(Genre(
    name="rock",
    description="Rock: driving drums, distorted power chords, eighth-note bass.",
    bpm_range=(110, 145),
    humanize=0.8, original_drums=0.3, original_lowcut=100, saturation=0.35, reverb=0.1, eq=(1.5, 1.5, 1),
    layers=[
        Layer("kick", "X.....x.X.......", gain_db=-3),
        Layer("snare", "....X.......X...", gain_db=-4),
        Layer("hat", EIGHTHS, gain_db=-14, pan=0.25),
        Layer("crash", "X" + "." * 63, gain_db=-12),
        Layer("bass", EIGHTHS, notes="R", octave=1, gain_db=-6, length=1.8),
        Layer("power", EIGHTHS, notes="R", octave=2, gain_db=-12, pan=-0.3, length=1.8),
    ],
    ai_prompt="hard rock, driving drums, distorted electric guitar power chords, bass guitar, energetic live band",
    tags=["band"],
))

_add(Genre(
    name="reggae",
    description="Reggae one-drop: kick and rim on beat three, organ/guitar skank on the off-beats, round bass.",
    bpm_range=(70, 90),
    swing=0.1, humanize=0.8, original_drums=0.25, original_lowcut=110, reverb=0.15, delay=0.18, eq=(2, 0, 0),
    layers=[
        Layer("kick", "........X.......", gain_db=-3),
        Layer("rim", "........X.......", gain_db=-8),
        Layer("hat", "x.x.x.x.x.x.x.x.", gain_db=-18),
        Layer("organ", "..x...x...x...x.", notes="C", octave=4, gain_db=-11, length=0.8),
        Layer("bass", "x..x....x.x..x..", notes="RR53", octave=1, gain_db=-5, length=2),
    ],
    ai_prompt="roots reggae, one drop drum beat, offbeat guitar skank and organ bubble, deep round bassline, dub echo",
    tags=["caribbean"],
))

_add(Genre(
    name="disco",
    description="Disco / nu-disco: four-on-the-floor, open hats, octave-jumping bass, lush strings.",
    bpm_range=(112, 124),
    original_drums=0.3, original_lowcut=110, reverb=0.15, width=1.25, eq=(1, 0, 2),
    layers=[
        Layer("kick", FOUR_ON_FLOOR, gain_db=-3),
        Layer("clap", BACKBEAT, gain_db=-8),
        Layer("openhat", OFFBEAT_8, gain_db=-12),
        Layer("tambourine", SIXTEENTHS, gain_db=-24),
        Layer("bass", EIGHTHS, notes="R8", octave=1, gain_db=-6, length=1.6),
        Layer("pad", "x...............", notes="C", octave=4, gain_db=-15, length=16),
    ],
    ai_prompt="70s disco, four on the floor, octave bassline, funky rhythm guitar, lush string section, glitter ball",
    tags=["dance"],
))

_add(Genre(
    name="synthwave",
    description="80s synthwave: gated drums, arpeggiated synths, big pads.",
    bpm_range=(95, 118),
    original_drums=0.3, original_lowcut=120, reverb=0.3, delay=0.15, width=1.4, eq=(1, -1, 2),
    layers=[
        Layer("kick", "X.......X.......", gain_db=-3),
        Layer("snare", BACKBEAT, gain_db=-5),
        Layer("hat", EIGHTHS, gain_db=-16),
        Layer("bass", SIXTEENTHS, notes="R", octave=1, gain_db=-8, length=0.8),
        Layer("lead", SIXTEENTHS, notes="A", octave=4, gain_db=-17, pan=0.3, length=0.9),
        Layer("pad", "x...............", notes="C", octave=3, gain_db=-14, length=16),
    ],
    ai_prompt="80s synthwave, retro analog synthesizers, arpeggios, gated reverb drums, neon, outrun",
    tags=["electronic", "retro"],
))


def get(name: str) -> Genre:
    key = name.lower().replace("-", "").replace(" ", "")
    aliases = {"dance": "edm", "electronic": "edm", "hiphop": "hiphop", "rap": "hiphop", "boombap": "hiphop",
               "lofihiphop": "lofi", "chill": "lofi", "country": "country", "western": "country", "80s": "synthwave",
               "retro": "synthwave", "funk": "disco"}
    key = aliases.get(key, key)
    if key not in GENRES:
        raise KeyError(f"unknown genre '{name}'. Built in: {', '.join(GENRES)}. Or use --style to describe one.")
    return GENRES[key]
