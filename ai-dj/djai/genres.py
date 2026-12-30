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
    original_music: float = 1.0  # gain on the song's own instruments (chords, synths, guitars)
    original_vocals: float = 1.0  # gain on the song's vocals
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
    bitcrush: int = 0  # bit depth for a crunchy digital sound (0 = off)
    builds: bool = False  # add build-ups (snare roll, riser) before big drops
    form: str = "festival"  # how a dance remix is dressed: festival (big synths), anthem (one tune, one rhythm, for a crowd), tropical (soft plucks, piano) or folk (guitar, piano, stacked lead)
    ai_prompt: str = ""
    tags: list[str] = field(default_factory=list)
    category: str = "Other"
    slow_range: tuple[float, float] | None = None  # a second, slower home some styles have
    label: str = ""

    def __post_init__(self):
        self.label = self.label or self.name.replace("_", " ").title()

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
BOUNCE = "..X..X..X..X..X."  # every third 16th, never on the kick: the tropical-house groove
OFFBEAT_8 = "..x...x...x...x."
ANTHEM = "X..X..X..X..X.X."  # one rhythm that lead, chords and crowd all share
EIGHTHS = "x.x.x.x.x.x.x.x."
SIXTEENTHS = "xxxxxxxxxxxxxxxx"

GENRES: dict[str, Genre] = {}


def _add(g: Genre) -> None:
    GENRES[g.name] = g


_add(Genre(
    name="edm",
    description="Big-room / festival EDM: four-on-the-floor kick, pumping sidechain, supersaw stabs, rolling bass.",
    bpm_range=(127, 132),
    original_drums=0.25, original_lowcut=140, sidechain=0.85, reverb=0.12, width=1.3, eq=(2.5, -1, 2),
    layers=[
        Layer("clubkick", FOUR_ON_FLOOR, gain_db=0),
        Layer("clap", BACKBEAT, gain_db=-2),
        Layer("snare", BACKBEAT, gain_db=-8),
        Layer("openhat", OFFBEAT_8, gain_db=-1, pan=0.1),
        Layer("bass", ".xxx.xxx.xxx.xxx", notes="R", octave=1, gain_db=-5, length=0.9),
        Layer("supersaw", ANTHEM, notes="C", octave=4, gain_db=-9, length=1.6),
    ],
    form="anthem",
    ai_prompt="energetic festival EDM, big room house, four on the floor kick, sidechained supersaw chords, punchy bass, euphoric drop",
    tags=["electronic", "dance"],
))

_add(Genre(
    name="house",
    description="Classic/deep house: steady kick, shuffled hats, organ stabs and a groovy bass.",
    bpm_range=(119, 123),
    swing=0.12, original_drums=0.3, original_lowcut=120, sidechain=0.7, reverb=0.15, eq=(1.5, 0, 1),
    layers=[
        Layer("clubkick", FOUR_ON_FLOOR, gain_db=0),
        Layer("clap", BACKBEAT, gain_db=-2),
        Layer("openhat", OFFBEAT_8, gain_db=-2),
        Layer("shaker", SIXTEENTHS, gain_db=-14),
        Layer("bass", "x..x..x...x..x..", notes="R8R5", octave=1, gain_db=-6, length=1.5),
        Layer("organ", "...x.....x.x....", notes="C", octave=4, gain_db=-12, length=1.2),
    ],
    ai_prompt="deep house, warm groovy bassline, shuffled hi-hats, organ stabs, soulful, club",
    tags=["electronic", "dance"],
))

_add(Genre(
    name="tropical_house",
    label="Tropical house (Kygo style)",
    description="Slowed to a stroll: soft piano and strings, then a drop where chords and bass bounce together under gliding pan flutes.",
    bpm_range=(98, 108), slow_range=(78, 82),
    swing=0.12, humanize=0.35, original_drums=0.1, original_lowcut=120, sidechain=0.82, reverb=0.26, width=1.15, eq=(1.0, 0, -0.5),
    layers=[
        Layer("kick", FOUR_ON_FLOOR, gain_db=-2),
        Layer("snap", BACKBEAT, gain_db=-6),
        Layer("clap", BACKBEAT, gain_db=-14),
        Layer("tambourine", OFFBEAT_8, gain_db=-11, pan=0.2),
        Layer("hat", "x...x...x...x...", gain_db=-17, pan=-0.1),
        Layer("shaker", "x.-.x.-.x.-.x.-.", gain_db=-15, pan=-0.3),
        Layer("sub", BOUNCE, notes="R", octave=1, gain_db=-3, length=2.4),
        Layer("bass", BOUNCE, notes="R", octave=1, gain_db=-13, length=2.0),
        Layer("warmpiano", BOUNCE, notes="C", octave=3, gain_db=-7, length=2.0),
        Layer("strings", BOUNCE, notes="C", octave=3, gain_db=-13, length=1.9),
    ],
    form="tropical", category="Electronic", builds=True,
    ai_prompt="tropical house, gliding pan flute lead, warm piano and strings, finger snaps, tambourine, relaxed four on the floor beat, 100 bpm, sunny, uplifting, melodic",
    tags=["electronic", "dance", "summer"],
))

_add(Genre(
    name="country_edm",
    label="Country EDM",
    description="A country song for the dance floor: acoustic guitar and voice, then a club drop with banjo and big saws.",
    bpm_range=(124, 128),
    humanize=0.15, original_drums=0.1, original_lowcut=130, sidechain=0.85, reverb=0.12, width=1.2, eq=(2.5, 0, 1),
    layers=[
        Layer("clubkick", FOUR_ON_FLOOR, gain_db=1),
        Layer("clap", BACKBEAT, gain_db=-1),
        Layer("snare", BACKBEAT, gain_db=-7),
        Layer("openhat", OFFBEAT_8, gain_db=-2, pan=0.15),
        Layer("bass", ".xxx.xxx.xxx.xxx", notes="R", octave=1, gain_db=-5, length=0.9),
        Layer("supersaw", ANTHEM, notes="C", octave=4, gain_db=-12, length=1.6),
        Layer("banjo", "x.xxx.xxx.xxx.xx", notes="A", octave=4, gain_db=-16, pan=0.3, length=1.5),
        Layer("strum", "x...x.x.x...x.x.", notes="C", octave=3, gain_db=-16, pan=-0.3, length=3),
    ],
    form="folk", category="Electronic", builds=True,
    ai_prompt="country EDM party remix, acoustic guitar and banjo, four on the floor kick, big supersaw chords, singalong chorus over the drop, 128 bpm",
    tags=["electronic", "dance", "country"],
))

_add(Genre(
    name="progressive_house",
    label="Progressive house (Avicii style)",
    description="Folk meets festival: strummed guitar under the voice, then a drop with stacked piano and saws and the song's own tune as an anthem.",
    bpm_range=(122, 126),
    humanize=0.15, original_drums=0.1, original_lowcut=130, sidechain=0.85, reverb=0.16, width=1.25, eq=(2.0, -0.5, 1.5),
    layers=[
        Layer("clubkick", FOUR_ON_FLOOR, gain_db=0),
        Layer("clap", BACKBEAT, gain_db=-2),
        Layer("snare", BACKBEAT, gain_db=-8),
        Layer("openhat", OFFBEAT_8, gain_db=-1, pan=0.15),
        Layer("bass", ".xxx.xxx.xxx.xxx", notes="R", octave=1, gain_db=-5, length=0.9),
        Layer("piano", ANTHEM, notes="C", octave=4, gain_db=-5, length=2.2),
        Layer("supersaw", ANTHEM, notes="C", octave=4, gain_db=-12, length=1.6),
        Layer("strum", "x...x.x.x...x.x.", notes="C", octave=3, gain_db=-15, pan=-0.3, length=3),
    ],
    form="folk", category="Electronic", builds=True,
    ai_prompt="melodic progressive house with folk influences, acoustic guitar strumming, piano chords, bright layered synth lead, four on the floor, uplifting festival anthem, 126 bpm",
    tags=["electronic", "dance", "folk"],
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


# ---------------------------------------------------------------- more electronic

L = Layer  # shorthand for the long list below

_add(Genre(
    name="techno", description="Driving warehouse techno: relentless kick, rumbling sub, hypnotic hats and a dark stab.",
    bpm_range=(131, 137), original_drums=0.2, original_lowcut=150, sidechain=0.65, reverb=0.15, delay=0.12, eq=(2, -1, 1), builds=True,
    layers=[L("clubkick", FOUR_ON_FLOOR, gain_db=-1), L("openhat", OFFBEAT_8, gain_db=-4), L("shaker", SIXTEENTHS, gain_db=-13),
            L("clap", BACKBEAT, gain_db=-7), L("sub", "..x...x...x...x.", octave=1, gain_db=-7, length=1.5),
            L("pad", "x..x..x.........", notes="C", octave=3, gain_db=-17, length=1)],
    ai_prompt="dark hypnotic berlin techno, driving kick, rumbling bass, metallic percussion", category="Electronic",
))
_add(Genre(
    name="tech_house", label="Tech House", description="Groovy tech house: punchy kick, shuffled shakers, rolling bassline and percussion.",
    bpm_range=(125, 129), swing=0.1, original_drums=0.25, original_lowcut=130, sidechain=0.55, reverb=0.1, eq=(2, 0, 1), builds=True,
    layers=[L("clubkick", FOUR_ON_FLOOR, gain_db=-1), L("clap", BACKBEAT, gain_db=-3), L("shaker", SIXTEENTHS, gain_db=-12),
            L("openhat", OFFBEAT_8, gain_db=-5), L("conga", "..x....x..x.x...", gain_db=-14, pan=0.3),
            L("bass", "..X...X..X....X...X...X..X..X.X.", notes="RRR8", octave=1, gain_db=-5, length=1.3)],
    ai_prompt="groovy tech house, rolling bassline, shuffled percussion, club", category="Electronic",
))
_add(Genre(
    name="trance", description="Uplifting trance: rolling offbeat bass, soaring supersaw arpeggios, euphoric pads and big build-ups.",
    bpm_range=(136, 141), original_drums=0.25, original_lowcut=150, sidechain=0.75, reverb=0.25, delay=0.2, width=1.35, eq=(1.5, -1, 2), builds=True,
    layers=[L("clubkick", FOUR_ON_FLOOR, gain_db=-1), L("openhat", OFFBEAT_8, gain_db=-2), L("clap", BACKBEAT, gain_db=-4),
            L("bass", ".xxx.xxx.xxx.xxx", octave=1, gain_db=-6, length=0.8),
            L("supersaw", SIXTEENTHS, notes="A", octave=4, gain_db=-15, length=0.9),
            L("pad", "x...............", notes="C", octave=3, gain_db=-16, length=16)],
    ai_prompt="uplifting euphoric trance, supersaw arpeggios, rolling offbeat bass, big breakdown", category="Electronic",
))
_add(Genre(
    name="dubstep", description="Dubstep: half-time drums, heavy wobble bass and sub drops.",
    bpm_range=(138, 145), original_drums=0.15, original_lowcut=160, saturation=0.25, reverb=0.1, eq=(3, 0, 1.5), width=1.2, builds=True,
    layers=[L("kick", "X.........X.....", gain_db=-1), L("snare", "........X.......", gain_db=-3), L("clap", "........X.......", gain_db=-8),
            L("hat", "x.x.x.x.x.x.x.x.", gain_db=-16), L("wobble", "x.......x...x...", notes="RR5R", octave=1, gain_db=-5, length=4),
            L("sub", "x...............", octave=1, gain_db=-10, length=8)],
    ai_prompt="heavy dubstep, half time drums, aggressive wobble bass, massive drop", category="Electronic",
))
_add(Genre(
    name="dnb", label="Drum & Bass", description="Drum & bass: fast two-step breakbeat, rolling reese bass, atmospheric pads.",
    bpm_range=(170, 176), original_drums=0.15, original_lowcut=150, reverb=0.15, eq=(2, 0, 2), builds=True,
    layers=[L("kick", "X.........X.....", gain_db=-1), L("snare", "....X.......X...", gain_db=-2), L("hat", EIGHTHS, gain_db=-14),
            L("shaker", SIXTEENTHS, gain_db=-22), L("reese", "x.......x.x.....", notes="R", octave=1, gain_db=-6, length=6),
            L("pad", "x...............", notes="C", octave=3, gain_db=-17, length=16)],
    ai_prompt="liquid drum and bass, fast breakbeat, rolling reese bass, atmospheric pads", category="Electronic",
))
_add(Genre(
    name="future_bass", label="Future Bass", description="Future bass: big detuned chords that swell and pump, half-time snare, sparkly leads.",
    bpm_range=(140, 160), original_drums=0.2, original_lowcut=150, sidechain=0.7, reverb=0.2, width=1.4, eq=(1.5, 0, 2.5), builds=True,
    layers=[L("kick", "X.........X.....", gain_db=-1), L("snare", "........X.......", gain_db=-3), L("hat", "x.x.x.x.xxx.x.x.", gain_db=-15),
            L("supersaw", "x.x...x.x...x...", notes="C", octave=4, gain_db=-11, length=2),
            L("sub", "x.......x.......", octave=1, gain_db=-8, length=7), L("bell", "..x...x...x..x..", notes="A", octave=5, gain_db=-18)],
    ai_prompt="future bass, lush detuned supersaw chords, sidechain pumping, sparkly melody", category="Electronic",
))
_add(Genre(
    name="ukgarage", label="UK Garage", description="UK garage / 2-step: skippy swung drums, organ stabs, bouncy bass.",
    bpm_range=(130, 136), swing=0.22, original_drums=0.25, original_lowcut=130, sidechain=0.25, reverb=0.12, eq=(1.5, 0, 1),
    layers=[L("kick", "X.........X.....", gain_db=-1), L("snare", BACKBEAT, gain_db=-5), L("hat", "..x...x.x.x...x.", gain_db=-13),
            L("shaker", SIXTEENTHS, gain_db=-21), L("organ", "...x..x.....x...", notes="C", octave=4, gain_db=-12, length=1),
            L("bass", "x..x....x.x..x..", notes="R5R8", octave=1, gain_db=-5, length=2)],
    ai_prompt="uk garage 2-step, skippy swung drums, organ stabs, bouncy bassline", category="Electronic",
))
_add(Genre(
    name="hardstyle", description="Hardstyle: distorted pitched kicks, screeching supersaw leads, euphoric build-ups.",
    bpm_range=(145, 153), original_drums=0.15, original_lowcut=180, saturation=0.3, reverb=0.2, width=1.3, eq=(1, 0, 2), builds=True,
    layers=[L("hardkick", FOUR_ON_FLOOR, gain_db=-1), L("clap", BACKBEAT, gain_db=-4), L("openhat", OFFBEAT_8, gain_db=-5),
            L("reversebass", "..X...X...X...X.", octave=1, gain_db=-5, length=1.9),
            L("supersaw", "x..x..x.x..x..x.", notes="A", octave=4, gain_db=-13, length=2)],
    ai_prompt="euphoric hardstyle, distorted kick drums, screeching supersaw lead", category="Electronic",
))
_add(Genre(
    name="jersey_club", label="Jersey Club", description="Jersey club: bouncy bed-squeak kick pattern, chopped vocals feel, claps on every beat.",
    bpm_range=(138, 145), original_drums=0.2, original_lowcut=140, eq=(2, 0, 1),
    layers=[L("kick", "X..X..X.X.X..X..", gain_db=-1), L("clap", "X...X...X...X...", gain_db=-9), L("hat", EIGHTHS, gain_db=-16),
            L("sub", "x.......x.......", octave=1, gain_db=-8, length=6), L("bell", "....x.......x...", notes="5", octave=5, gain_db=-17)],
    ai_prompt="jersey club, bouncy kick pattern, chopped vocal samples, energetic", category="Electronic",
))
_add(Genre(
    name="phonk", description="Drift phonk: Memphis cowbell melodies, distorted 808s, triplet hats.",
    bpm_range=(130, 145), original_drums=0.2, original_lowcut=150, saturation=0.4, reverb=0.08, eq=(3, 0, 1),
    layers=[L("kick808", "X.....X...X.....", octave=1, gain_db=-2, length=5), L("snare", "....X.......X...", gain_db=-5),
            L("hat", "x.xxx.x.x.xxx.x.", gain_db=-15), L("cowbell", "x..x..x...x.x...", gain_db=-11),
            L("bell", "x..x..x...x.x...", notes="A", octave=5, gain_db=-16, length=1)],
    ai_prompt="drift phonk, memphis cowbell melody, distorted 808 bass, dark aggressive", category="Hip-hop & R&B",
))
_add(Genre(
    name="chiptune", description="Chiptune / 8-bit: square-wave arpeggios and bass like an old game console.",
    bpm_range=(120, 150), original_drums=0.1, original_music=0.6, original_lowcut=150, bitcrush=8, eq=(0, 0, 1),
    layers=[L("kick", "X.......X.......", gain_db=-4), L("snare", BACKBEAT, gain_db=-7), L("hat", EIGHTHS, gain_db=-17),
            L("chip", EIGHTHS, notes="R8", octave=2, gain_db=-8, length=1.5),
            L("chip", SIXTEENTHS, notes="A", octave=4, gain_db=-14, length=0.9, name="chip arp")],
    ai_prompt="8-bit chiptune, nes square wave arpeggios, retro video game music", category="Electronic",
))
_add(Genre(
    name="ambient", description="Ambient / chill-out: drums dissolved, slow pads, bells and a huge space.",
    bpm_range=(60, 90), original_drums=0.05, original_music=0.7, reverb=0.45, delay=0.25, lowpass_hz=9000, width=1.4, eq=(0, -1, 0),
    layers=[L("pad", "x...............", notes="C", octave=3, gain_db=-8, length=16, follow_energy=False),
            L("choir", "x...............................", notes="C", octave=3, gain_db=-14, length=32, follow_energy=False),
            L("bell", "x.....x.........x.......x.......", notes="A", octave=5, gain_db=-16, follow_energy=False)],
    ai_prompt="ambient soundscape, lush evolving pads, soft bells, spacious reverb, calm", category="Chill",
))

# ---------------------------------------------------------------- hip-hop & r&b

_add(Genre(
    name="drill", description="UK/NY drill: sliding 808s, triplet hats, off-kilter snares.",
    bpm_range=(140, 145), original_drums=0.15, original_lowcut=150, saturation=0.2, reverb=0.1, eq=(3, -1, 1),
    layers=[L("kick808", "X.....X.........X.......X..X....", octave=1, gain_db=-2, length=5),
            L("snare", "........X..............X........", gain_db=-4),
            L("hat", "x.x.xx.x.x.x.x.xx.x.x.xx.x.x.x.x", gain_db=-14),
            L("pad", "x...............................", notes="C", octave=3, gain_db=-18, length=32)],
    ai_prompt="dark uk drill beat, sliding 808 bass, triplet hi-hats, ominous strings", category="Hip-hop & R&B",
))
_add(Genre(
    name="rnb", label="R&B", description="Smooth R&B: laid-back swung drums, warm Rhodes chords and deep sub bass.",
    bpm_range=(85, 100), swing=0.15, humanize=0.5, original_drums=0.2, original_lowcut=120, reverb=0.18, eq=(1.5, 0, 1),
    layers=[L("kick", "X......X..X.....", gain_db=-3), L("clap", BACKBEAT, gain_db=-7), L("hat", SIXTEENTHS, gain_db=-20),
            L("rhodes", "x.......x.......", notes="C", octave=3, gain_db=-10, length=8),
            L("sub", "X......x..X.....", octave=1, gain_db=-6, length=3)],
    ai_prompt="smooth contemporary r&b, laid back drums, warm rhodes chords, deep bass, sensual", category="Hip-hop & R&B",
))

# ---------------------------------------------------------------- latin & global

_add(Genre(
    name="reggaeton", description="Reggaeton: the dembow rhythm, deep bass and bright plucks.",
    bpm_range=(88, 100), original_drums=0.2, original_lowcut=130, reverb=0.1, eq=(2, 0, 1.5),
    layers=[L("kick", FOUR_ON_FLOOR, gain_db=-2), L("snare", "...x..x....x..x.", gain_db=-5), L("hat", EIGHTHS, gain_db=-16),
            L("sub", "x.....x.x.......", notes="R", octave=1, gain_db=-6, length=3),
            L("pluck", "x..x..x...x..x..", notes="C", octave=4, gain_db=-13, length=1)],
    ai_prompt="reggaeton, dembow rhythm, deep bass, latin pop, perreo", category="Latin & global",
))
_add(Genre(
    name="moombahton", description="Moombahton: dembow groove at house-music tempo with big synth stabs.",
    bpm_range=(106, 112), original_drums=0.2, original_lowcut=140, sidechain=0.3, reverb=0.1, eq=(2, 0, 1.5), builds=True,
    layers=[L("kick", FOUR_ON_FLOOR, gain_db=-1), L("snare", "...x..x....x..x.", gain_db=-5), L("conga", "..x.x.....x.x...", gain_db=-14),
            L("bass", "x.....x.x.......", notes="R", octave=1, gain_db=-5, length=3),
            L("supersaw", "x..x..x.........", notes="C", octave=4, gain_db=-13, length=1.5)],
    ai_prompt="moombahton, dembow drums, big synth stabs, tropical bass", category="Latin & global",
))
_add(Genre(
    name="afrobeats", description="Afrobeats: bouncy syncopated percussion, shakers, warm keys and guitar licks.",
    bpm_range=(100, 115), swing=0.1, humanize=0.6, original_drums=0.2, original_lowcut=120, reverb=0.12, eq=(1.5, 0, 1),
    layers=[L("kick", "X..x..X...X..x..", gain_db=-2), L("rim", "...x..x....x..x.", gain_db=-9), L("shaker", SIXTEENTHS, gain_db=-16),
            L("conga", "x.x..x.x..x.x...", gain_db=-13, pan=0.3),
            L("sub", "x..x......x.....", notes="R5", octave=1, gain_db=-6, length=3),
            L("guitar", "..x...x...x..x..", notes="A", octave=4, gain_db=-15, pan=-0.3, length=1),
            L("rhodes", "x.......x.......", notes="C", octave=3, gain_db=-14, length=7)],
    ai_prompt="afrobeats, bouncy syncopated percussion, shakers, highlife guitar, warm keys", category="Latin & global",
))
_add(Genre(
    name="amapiano", description="Amapiano: gliding log-drum bass, airy shakers, jazzy piano chords.",
    bpm_range=(110, 115), swing=0.12, original_drums=0.2, original_lowcut=120, reverb=0.18, eq=(2, 0, 1),
    layers=[L("kick", FOUR_ON_FLOOR, gain_db=-5), L("shaker", SIXTEENTHS, gain_db=-15), L("rim", "....x.......x...", gain_db=-10),
            L("logdrum", "x.....x...x.x...x.....x.x...x...", notes="RR5RR8R5", octave=1, gain_db=-3, length=3),
            L("piano", "..x.......x..x..", notes="C", octave=3, gain_db=-12, length=2)],
    ai_prompt="amapiano, log drum bass, airy shakers, jazzy piano chords, south african house", category="Latin & global",
))
_add(Genre(
    name="dancehall", description="Dancehall: punchy syncopated riddim, bubbling bass, steel-pan colour.",
    bpm_range=(95, 105), original_drums=0.2, original_lowcut=120, reverb=0.1, delay=0.1, eq=(2, 0, 1),
    layers=[L("kick", "X..X..X.X..X..X.", gain_db=-2), L("snare", "....X.......X...", gain_db=-5), L("hat", EIGHTHS, gain_db=-16),
            L("bass", "x..x..x.x..x..x.", notes="R5R8", octave=1, gain_db=-6, length=2),
            L("steelpan", "..x...x...x..x..", notes="A", octave=4, gain_db=-14)],
    ai_prompt="modern dancehall riddim, syncopated drums, bubbling bass, caribbean", category="Latin & global",
))
_add(Genre(
    name="bossa_nova", label="Bossa Nova", description="Bossa nova: soft syncopated guitar chords, brushed rim clicks and a gentle bass.",
    bpm_range=(110, 140), humanize=0.8, original_drums=0.05, original_music=0.6, original_lowcut=100, reverb=0.15, eq=(0, 0.5, 0),
    layers=[L("rim", "x..x..x...x..x..", gain_db=-11), L("shaker", SIXTEENTHS, gain_db=-22), L("kick", "X..x....X..x....", gain_db=-9),
            L("upright", "x..x....x..x....", notes="R5", octave=1, gain_db=-5, length=3),
            L("pluck", "x..x..x...x..x..", notes="C", octave=3, gain_db=-10, length=2)],
    ai_prompt="bossa nova, nylon guitar syncopated chords, brushed drums, soft upright bass, brazilian jazz", category="Latin & global",
))
_add(Genre(
    name="salsa", description="Salsa: clave, congas and cowbell, piano montuno and a tumbao bass.",
    bpm_range=(90, 105), humanize=0.6, original_drums=0.15, original_lowcut=120, reverb=0.12, eq=(1, 1, 1.5),
    layers=[L("clave", "x.....x.....x.......x...x.......", gain_db=-8), L("conga", "..x.xx....x.xx..", gain_db=-10),
            L("cowbell", "x...x...x...x...", gain_db=-14), L("piano", EIGHTHS, notes="A", octave=4, gain_db=-11, length=1),
            L("upright", "...x..x....x..x.", notes="R5", octave=1, gain_db=-5, length=3),
            L("brass", "x.........x.....", notes="C", octave=4, gain_db=-14, length=2)],
    ai_prompt="salsa, clave rhythm, congas and timbales, piano montuno, horn section", category="Latin & global",
))
_add(Genre(
    name="celtic", description="Celtic: fiddle and flute jigs over accordion chords and a bodhrán pulse.",
    bpm_range=(110, 130), shuffle=0.5, humanize=0.8, original_drums=0.1, original_music=0.6, reverb=0.2, eq=(0, 1, 1),
    layers=[L("conga", "x.xx..x.x.xx..x.", gain_db=-11), L("fiddle", EIGHTHS, notes="A", octave=4, gain_db=-12, length=1.2),
            L("flute", "x...x...x...x...", notes="5385", octave=5, gain_db=-16, length=3),
            L("accordion", "x...x...x...x...", notes="C", octave=3, gain_db=-14, length=2),
            L("upright", "x.......x.......", notes="R5", octave=1, gain_db=-7, length=6)],
    ai_prompt="irish celtic folk, fiddle and tin whistle jig, accordion, bodhran", category="Latin & global",
))

# ---------------------------------------------------------------- band & acoustic

_add(Genre(
    name="bluegrass", description="Bluegrass: banjo rolls, mandolin chops on the off-beat, fiddle and upright bass.",
    bpm_range=(120, 150), humanize=1.0, original_drums=0.1, original_music=0.6, original_lowcut=100, reverb=0.12, eq=(0, 1, 1.5),
    layers=[L("banjo", SIXTEENTHS, notes="A", octave=3, gain_db=-14, pan=0.4, length=1.5),
            L("strum", "....x.......x...", notes="C", octave=4, gain_db=-10, pan=-0.3, length=0.6),
            L("upright", "x.......x.......", notes="R5", octave=1, gain_db=-4, length=6),
            L("fiddle", "x.......x.......", notes="35", octave=4, gain_db=-15, length=7)],
    ai_prompt="fast bluegrass, banjo rolls, mandolin chop, fiddle, upright bass, appalachian", category="Band & acoustic",
))
_add(Genre(
    name="metal", description="Metal: double-kick drums, palm-muted chugging power chords, heavy distortion.",
    bpm_range=(140, 180), humanize=0.4, original_drums=0.2, original_lowcut=120, saturation=0.5, reverb=0.08, eq=(2, 0.5, 1.5),
    layers=[L("kick", "XxXxXxXxXxXxXxXx", gain_db=-6), L("snare", BACKBEAT, gain_db=-3), L("crash", "X" + "." * 31, gain_db=-12),
            L("hat", EIGHTHS, gain_db=-16), L("power", "x.x.xxx.x.x.xxx.", octave=1, gain_db=-9, pan=-0.3, length=0.9),
            L("bass", "x.x.xxx.x.x.xxx.", octave=1, gain_db=-8, length=0.9)],
    ai_prompt="heavy metal, double kick drums, distorted palm muted guitar riffs, aggressive", category="Band & acoustic",
))
_add(Genre(
    name="punk", description="Punk rock: fast, loud, eight-to-the-bar power chords and bashing drums.",
    bpm_range=(160, 190), humanize=0.8, original_drums=0.25, original_lowcut=100, saturation=0.4, eq=(1, 1.5, 1),
    layers=[L("kick", "X.x.X.x.X.x.X.x.", gain_db=-3), L("snare", BACKBEAT, gain_db=-3), L("hat", EIGHTHS, gain_db=-13),
            L("power", EIGHTHS, octave=2, gain_db=-10, length=1.8), L("bass", EIGHTHS, octave=1, gain_db=-7, length=1.8)],
    ai_prompt="fast punk rock, distorted power chords, energetic drums, raw garage", category="Band & acoustic",
))
_add(Genre(
    name="funk", description="Funk: tight ghost-noted drums, slap bass, chicken-scratch guitar and horn stabs.",
    bpm_range=(100, 115), swing=0.08, humanize=0.7, original_drums=0.2, original_lowcut=120, eq=(1, 1, 1.5),
    layers=[L("kick", "X..X..X...X..X..", gain_db=-2), L("snare", "-...X..-.-..X..-", gain_db=-4), L("hat", SIXTEENTHS, gain_db=-17),
            L("bass", "x..x.xx.x.x..x.x", notes="R8R5", octave=1, gain_db=-5, length=1),
            L("guitar", "..x...x...x...x.", notes="C", octave=4, gain_db=-14, pan=0.35, length=0.5),
            L("brass", "x.........x.....", notes="C", octave=4, gain_db=-12, length=1.5)],
    ai_prompt="70s funk, tight drums with ghost notes, slap bass, wah guitar, horn stabs", category="Band & acoustic",
))
_add(Genre(
    name="soul", label="Soul / Motown", description="Motown soul: tambourine on the backbeat, melodic bass, piano, strings and horns.",
    bpm_range=(100, 120), humanize=0.7, original_drums=0.25, original_lowcut=110, reverb=0.15, eq=(0.5, 1, 1),
    layers=[L("kick", "X.x.....X.x.....", gain_db=-4), L("snare", BACKBEAT, gain_db=-5), L("tambourine", "x...X...x...X...", gain_db=-11),
            L("bass", "x..x..x.x..x..x.", notes="R5R8", octave=1, gain_db=-5, length=2),
            L("piano", "x...x...x...x...", notes="C", octave=3, gain_db=-12, length=2),
            L("strings", "x...............", notes="C", octave=4, gain_db=-16, length=16),
            L("brass", "............x...", notes="C", octave=4, gain_db=-14, length=2)],
    ai_prompt="1960s motown soul, tambourine, melodic bass, piano, string section, horns", category="Band & acoustic",
))
_add(Genre(
    name="gospel", description="Gospel: Hammond organ, choir, piano and hand claps.",
    bpm_range=(70, 100), swing=0.12, humanize=0.6, original_drums=0.2, original_lowcut=110, reverb=0.25, eq=(0.5, 0.5, 1),
    layers=[L("kick", "X.......X..x....", gain_db=-4), L("clap", BACKBEAT, gain_db=-6),
            L("organ", "x.......x.......", notes="C", octave=3, gain_db=-11, length=8),
            L("choir", "x...............", notes="C", octave=4, gain_db=-12, length=16),
            L("piano", "..x...x...x...x.", notes="C", octave=4, gain_db=-14, length=1),
            L("bass", "x.......x..x....", notes="R5R", octave=1, gain_db=-6, length=3)],
    ai_prompt="gospel, hammond organ, choir, piano, hand claps, church", category="Band & acoustic",
))
_add(Genre(
    name="blues", description="Blues shuffle: triplet swing, walking bass, boogie guitar and organ.",
    bpm_range=(70, 100), shuffle=0.6, humanize=0.8, original_drums=0.2, original_lowcut=110, reverb=0.15, saturation=0.15, eq=(0.5, 1, 0.5),
    layers=[L("kick", "X.......X.......", gain_db=-4), L("snare", BACKBEAT, gain_db=-5), L("hat", EIGHTHS, gain_db=-15),
            L("upright", EIGHTHS, notes="R35835", octave=1, gain_db=-5, length=1.8),
            L("guitar", EIGHTHS, notes="R5", octave=2, gain_db=-14, pan=-0.3, length=1.5),
            L("organ", "x...............", notes="C", octave=3, gain_db=-17, length=16)],
    ai_prompt="chicago blues shuffle, walking bass, electric blues guitar, hammond organ", category="Band & acoustic",
))
_add(Genre(
    name="jazz", description="Swing jazz: spang-a-lang ride, walking upright bass, piano comping and brushes.",
    bpm_range=(110, 170), shuffle=0.67, humanize=0.9, original_drums=0.05, original_music=0.7, original_lowcut=110, reverb=0.18, eq=(0, 0.5, 0.5),
    layers=[L("hat", "x...x.x.x...x.x.", gain_db=-12), L("rim", "....x.......x...", gain_db=-12), L("kick", "x.......x.......", gain_db=-12),
            L("upright", "x...x...x...x...", notes="R357", octave=1, gain_db=-4, length=3.5),
            L("piano", "....x..x.....x..", notes="C", octave=3, gain_db=-11, length=1.5),
            L("vibes", "x.......x.......", notes="A", octave=4, gain_db=-17, length=4)],
    ai_prompt="swing jazz trio, walking upright bass, ride cymbal, piano comping, smoky club", category="Band & acoustic",
))
_add(Genre(
    name="acoustic", label="Acoustic / Unplugged", description="Unplugged: electronic sounds pulled back, acoustic guitar, upright bass, shaker and piano.",
    bpm_range=(60, 140), humanize=1.0, original_drums=0.0, original_music=0.35, original_lowcut=100, reverb=0.15, eq=(0, 1, 0.5),
    layers=[L("strum", "x...x.x.x...x.x.", notes="C", octave=3, gain_db=-7, length=3),
            L("upright", "x.......x.......", notes="R5", octave=1, gain_db=-5, length=6),
            L("shaker", EIGHTHS, gain_db=-19), L("piano", "x...............", notes="C", octave=4, gain_db=-16, length=12)],
    ai_prompt="acoustic unplugged, acoustic guitar strumming, upright bass, shaker, intimate", category="Band & acoustic",
))
_add(Genre(
    name="piano_ballad", label="Piano Ballad", description="Piano ballad: drums removed, flowing piano arpeggios and soft strings.",
    bpm_range=(60, 90), humanize=0.7, original_drums=0.0, original_music=0.3, original_lowcut=100, reverb=0.3, eq=(0, 0, 0.5),
    layers=[L("piano", "x.......x.......", notes="C", octave=3, gain_db=-7, length=8, follow_energy=False),
            L("piano", "..x.x.x...x.x.x.", notes="A", octave=4, gain_db=-14, length=2, follow_energy=False, name="piano arpeggio"),
            L("strings", "x...............", notes="C", octave=4, gain_db=-17, length=16)],
    ai_prompt="emotional piano ballad, solo grand piano, soft strings, intimate", category="Band & acoustic",
))
_add(Genre(
    name="orchestral", label="Orchestral / Cinematic", description="Cinematic: strings, brass, choir, timpani hits and impacts.",
    bpm_range=(70, 110), original_drums=0.1, original_music=0.4, original_lowcut=110, reverb=0.35, width=1.4, eq=(1, 0, 1), builds=True,
    layers=[L("strings", "x.......x.......", notes="C", octave=3, gain_db=-8, length=8),
            L("strings", EIGHTHS, notes="R8", octave=2, gain_db=-14, length=1.5, name="string ostinato"),
            L("brass", "x...............", notes="C", octave=3, gain_db=-12, length=6),
            L("choir", "x...............................", notes="C", octave=4, gain_db=-15, length=32),
            L("kick808", "X.......X.......", octave=1, gain_db=-8, length=4, name="timpani"),
            L("impact", "X" + "." * 127, gain_db=-8)],
    ai_prompt="epic cinematic orchestral, soaring strings, powerful brass, choir, timpani, film score", category="Band & acoustic",
))

CATEGORY_OF = {
    "edm": "Electronic", "house": "Electronic", "synthwave": "Electronic", "disco": "Band & acoustic",
    "hiphop": "Hip-hop & R&B", "trap": "Hip-hop & R&B", "lofi": "Chill", "country": "Band & acoustic",
    "rock": "Band & acoustic", "reggae": "Latin & global",
}
for _name, _cat in CATEGORY_OF.items():
    GENRES[_name].category = _cat
for _name in ("edm", "house", "synthwave", "trap"):
    GENRES[_name].builds = _name in ("edm", "trap")
GENRES["hiphop"].label = "Hip-Hop (boom bap)"
GENRES["edm"].label = "EDM"
GENRES["lofi"].label = "Lo-fi"

CATEGORY_ORDER = ["Electronic", "Hip-hop & R&B", "Latin & global", "Band & acoustic", "Chill", "Other"]


def by_category() -> dict[str, list[Genre]]:
    out: dict[str, list[Genre]] = {c: [] for c in CATEGORY_ORDER}
    for g in GENRES.values():
        out.setdefault(g.category, []).append(g)
    return {c: gs for c, gs in out.items() if gs}


def fuse(base: Genre, drums_from: Genre | None = None, music_from: Genre | None = None) -> Genre:
    """Genre mash-up: e.g. trap drums under country instruments ("country trap")."""
    from dataclasses import replace

    from .instruments import role

    drums_src = drums_from or base
    music_src = music_from or base
    layers = [l for l in drums_src.layers if role(l.sound) == "drums"]
    layers += [l for l in music_src.layers if role(l.sound) != "drums"]
    name = "_".join(dict.fromkeys(g.name for g in (music_src, drums_src)))
    lo = min(drums_src.bpm_range[0], music_src.bpm_range[0])
    hi = max(drums_src.bpm_range[1], music_src.bpm_range[1])
    return replace(
        base, name=name, label=" + ".join(dict.fromkeys(g.label for g in (music_src, drums_src))),
        description=f"{music_src.label} instruments over {drums_src.label} drums",
        layers=layers, bpm_range=drums_src.bpm_range if drums_from else (lo, hi),
        swing=drums_src.swing, shuffle=drums_src.shuffle, sidechain=max(drums_src.sidechain, music_src.sidechain),
        ai_prompt=f"{music_src.ai_prompt}, with {drums_src.ai_prompt.split(',')[0]} drums",
    )

def get(name: str) -> Genre:
    key = name.lower().replace("-", "").replace(" ", "")
    if key in GENRES or name in GENRES:
        return GENRES.get(key) or GENRES[name]
    key = key.replace("_", "")
    aliases = {"dance": "edm", "electronic": "edm", "hiphop": "hiphop", "rap": "hiphop", "boombap": "hiphop",
               "lofihiphop": "lofi", "chill": "lofi", "country": "country", "western": "country", "80s": "synthwave",
               "retro": "synthwave", "drumandbass": "dnb", "drumnbass": "dnb", "dnb": "dnb", "jungle": "dnb",
               "garage": "ukgarage", "2step": "ukgarage", "techhouse": "tech_house", "futurebass": "future_bass",
               "jerseyclub": "jersey_club", "bossanova": "bossa_nova", "bossa": "bossa_nova", "pianoballad": "piano_ballad",
               "ballad": "piano_ballad", "unplugged": "acoustic", "cinematic": "orchestral", "orchestra": "orchestral",
               "motown": "soul", "r&b": "rnb", "rnb": "rnb", "8bit": "chiptune", "irish": "celtic", "latin": "salsa",
               "afrobeat": "afrobeats", "heavymetal": "metal", "punkrock": "punk", "brostep": "dubstep",
               "tropical": "tropical_house", "tropicalhouse": "tropical_house", "kygo": "tropical_house", "trophouse": "tropical_house",
               "avicii": "progressive_house", "countryedm": "country_edm", "countryhouse": "country_edm", "countrydance": "country_edm",
               "bigbootie": "edm", "progressive": "progressive_house", "progressivehouse": "progressive_house",
               "folkhouse": "progressive_house", "folktronica": "progressive_house"}
    key = aliases.get(key, key)
    if key not in GENRES:
        raise KeyError(f"unknown genre '{name}'. Built in: {', '.join(GENRES)}. Or use --style to describe one.")
    return GENRES[key]
