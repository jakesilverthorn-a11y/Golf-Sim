"""Who plays a drop. Every dance style has a few line-ups, and the song decides which: the pros change what plays every
few bars (in 65 drops of two DJ sets a bar is only 0.41 alike to the one four bars later; one lead over one chord sound is 0.8+)."""

from __future__ import annotations

from dataclasses import dataclass

GUITARS, KEYS = ("acoustic guitar", "electric guitar", "slide guitar", "banjo"), ("piano", "electric piano", "organ")


@dataclass(frozen=True)
class Cast:
    name: str  # for the user
    lead: tuple  # (sound, semitones up, gain): plays the tune for eight bars
    other: tuple  # takes the tune over for the next eight; then they share it
    answer: tuple[str, str, str, int, float]  # sound, pattern, notes, octave, length: replies where the tune leaves room
    drums: tuple[str, str]  # percussion that joins in: sound, pattern
    fill: tuple[str, str] = ("tom", "........X.xxX.xx")  # into the next eight bars
    body: tuple[str, int, float] | None = None  # who hits the chords, if not the style's usual: sound, octave, length
    suits: tuple[str, ...] = ()  # instruments heard in a song that this line-up goes with


SNARES, SHOT = ("snare", "........x.x.xxxx"), ("zap", "........X.......")
CONGAS, BONGOS, TIMBALES, BELLS, COWS = (("conga", "..x..x.x..x..xx."), ("bongo", "x.xxx.xxx.xxx.xx"), ("timbale", "..x..x....x..x.."),
                                         ("agogo", "x..x..x...x.x..."), ("cowbell", "..x...x...x...x."))
CASTS: dict[str, tuple[Cast, ...]] = {
    "edm": (
        Cast("festival saws and horns", (("anthem", 0, 1.0), ("anthem", -12, 0.25), ("anthem", 12, 0.3), ("pluck", 0, 0.5)), (("horn", 0, 1.0), ("anthem", 12, 0.35)),
             ("horn", "X..X..X.X..X..X.", "C", 3, 1.6), TIMBALES, suits=("synth", "brass")),
        Cast("piano, strings and orchestra hits", (("piano", 0, 1.0), ("piano", 12, 0.6), ("anthem", 0, 0.6)), (("strings", 0, 0.8), ("fiddle", 12, 0.5), ("anthem", 0, 0.6)),
             ("orchhit", "X..X..X...X.X...", "R", 3, 2), CONGAS, SNARES, suits=("piano", "strings", "flute")),
        Cast("talk-box and electric guitar", (("talk", 0, 1.0), ("anthem", 12, 0.35), ("pluck", 0, 0.4)), (("guitar", 0, 1.0), ("slide", 12, 0.5), ("anthem", 0, 0.4)),
             ("growl", "X.X..XX.X..XX.X.", "RR8R", 2, 1.2), COWS, suits=(*GUITARS, "electric piano", "organ")),
    ),
    "progressive_house": (
        Cast("piano, then guitar and fiddle", (("piano", 0, 1.0), ("piano", 12, 0.6), ("softlead", 0, 0.5)), (("guitar", 0, 0.9), ("fiddle", 0, 0.7), ("anthem", 0, 0.5)),
             ("brass", "X..X..X.X.......", "C", 4, 2), CONGAS, suits=("piano", *GUITARS)),
        Cast("banjo and harmonica", (("banjo", 0, 1.0), ("guitar", 0, 0.6), ("anthem", 0, 0.4)), (("harmonica", 0, 0.9), ("piano", 12, 0.5), ("anthem", 0, 0.4)),
             ("strum", "X.X.X..X..X.X.X.", "C", 3, 1.5), COWS, SNARES, ("strum", 3, 2.4), ("acoustic guitar", "slide guitar", "banjo")),
        Cast("strings and trumpets", (("strings", 0, 0.8), ("piano", 0, 0.7), ("anthem", 0, 0.5)), (("trumpet", 0, 0.9), ("trumpet", 12, 0.3), ("anthem", 0, 0.5)),
             ("strings", "X...X...X.X.X.X.", "C", 4, 1.6), TIMBALES, suits=("strings", "brass", "synth", "flute")),
    ),
    "country_edm": (
        Cast("banjo and fiddle, slide guitar answering", (("banjo", 0, 1.0), ("fiddle", 0, 0.9), ("guitar", -12, 0.5)), (("harmonica", 0, 1.0), ("guitar", 0, 0.6), ("anthem", 0, 0.4)),
             ("slide", "X.....X...X.....", "A", 4, 4), COWS, SNARES, suits=("acoustic guitar", "banjo", "piano")),
        Cast("slide guitar and harmonica, banjo rolling", (("slide", 0, 1.0), ("guitar", 0, 0.6), ("anthem", 0, 0.35)), (("fiddle", 0, 1.0), ("fiddle", 12, 0.5), ("banjo", 0, 0.6)),
             ("banjo", "xxxxxxxxxxxxxxxx", "A", 4, 1), CONGAS, suits=("slide guitar", "strings", "synth")),
        Cast("rock guitars and brass", (("guitar", 0, 1.0), ("guitar", 12, 0.5), ("anthem", 0, 0.5)), (("trumpet", 0, 0.8), ("fiddle", 12, 0.6), ("guitar", 0, 0.5)),
             ("power", "X.X..X..X.X.X...", "R", 2, 1.6), TIMBALES, suits=("electric guitar", "brass", "organ")),
    ),
    "house": (
        Cast("piano house with a sax", (("pluck", 0, 1.0), ("supersaw", 0, 0.35)), (("sax", 0, 1.0), ("vibes", 12, 0.3)),
             ("stab", "..X..X....X..X..", "J", 4, 1.2), CONGAS, ("tom", "............X.xx"), suits=("piano", "brass", "synth")),
        Cast("organ house with trumpets and funk guitar", (("talk", 0, 1.0), ("pluck", 0, 0.6)), (("trumpet", 0, 0.9), ("trumpet", -12, 0.4)),
             ("funk", "x.xx.xX.x.xx.xX.", "J", 3, 1), BONGOS, ("timbale", "........x.xxX.xx"), ("organ", 4, 1.2), ("organ", "electric guitar", "electric piano")),
        Cast("disco strings and marimba", (("marimba", 0, 1.0), ("marimba", 12, 0.4), ("pluck", 0, 0.5)), (("strings", 0, 0.8), ("sax", 0, 0.6)),
             ("strings", "X.X.X...X.X.X.X.", "J", 5, 1.2), COWS, ("tom", "............X.xx"), suits=("strings", "acoustic guitar", "flute", "bells", "banjo", "slide guitar")),
    ),
    "tech_house": (
        Cast("plucks and a talking bass", (("pluck", 0, 1.0), ("lead", -12, 0.4)), (("talk", 0, 0.9), ("lead", -12, 0.4)),
             ("growl", "X..X..X.X...X.X.", "RR8R", 2, 1.2), BONGOS, SHOT, suits=("synth", "electric piano", "organ")),
        Cast("acid line and horn stabs", (("acid", -12, 1.0), ("pluck", 0, 0.6)), (("horn", 0, 0.9), ("acid", 0, 0.5)),
             ("horn", "X.....X...X.X...", "C", 3, 1.2), COWS, ("timbale", "........x.xxX.xx"), suits=("brass", "electric guitar", "piano")),
        Cast("marimba, agogo and trumpets", (("marimba", 0, 1.0), ("kalimba", 12, 0.5)), (("trumpet", 0, 0.9), ("marimba", 0, 0.5)),
             ("acid", "x.xxX.xx.xx.X.xx", "RR8R5R8R", 3, 1), BELLS, ("conga", "........x.xxX.xx"), suits=("bells", "flute", "acoustic guitar", "strings", "banjo", "slide guitar")),
    ),
    "techno": (
        Cast("driven lead, then acid", (("lead", 0, 1.0), ("supersaw", -12, 0.3)), (("acid", 0, 1.0), ("acid", -12, 0.5)),
             ("stab", "...X..X....X..X.", "C", 4, 1), BONGOS, SHOT, suits=("synth", "electric guitar")),
        Cast("rave hoover and stabs", (("hoover", 0, 1.0),), (("stab", 0, 1.0), ("stab", 12, 0.5)),
             ("orchhit", "X..X..X.........", "R", 3, 1.5), COWS, ("tom", "............XxXx"), suits=("brass", "organ", "piano")),
        Cast("bells and acid", (("bell", 0, 1.0), ("kalimba", 0, 0.7), ("lead", -12, 0.4)), (("lead", 0, 0.9), ("strings", 12, 0.4)),
             ("acid", "x.xxX.xx.xx.X.xx", "RR8R5R8R", 3, 1), BELLS, SHOT, suits=("bells", "strings", "flute", "electric piano", "acoustic guitar", "banjo", "slide guitar")),
    ),
    "trance": (
        Cast("plucks into wide saws", (("pluck", 0, 1.0), ("bell", 0, 0.5), ("supersaw", 0, 0.45)), (("anthem", 0, 1.0), ("strings", 12, 0.5)),
             ("acid", "x.xxX.xx.xx.X.xx", "A", 4, 1), BONGOS, SNARES, suits=("synth", "electric guitar", "organ")),
        Cast("piano, strings and choir", (("piano", 0, 1.0), ("pluck", 0, 0.6), ("supersaw", 0, 0.45)), (("strings", 0, 0.7), ("fiddle", 12, 0.5), ("anthem", 0, 0.7)),
             ("choir", "X.......X.......", "C", 4, 7), TIMBALES, SNARES, suits=("piano", "strings", "electric piano", "flute")),
        Cast("bells and harp-like guitar", (("bell", 0, 0.9), ("guitar", 0, 0.7), ("pluck", 0, 0.6)), (("anthem", 0, 0.9), ("flute", 12, 0.5)),
             ("kalimba", "xxxxxxxxxxxxxxxx", "A", 5, 1), CONGAS, SNARES, suits=("bells", "acoustic guitar", "banjo", "slide guitar", "brass")),
    ),
    "hardstyle": (
        Cast("screaming lead, then horns", (("lead", 0, 1.0), ("lead", 12, 0.5), ("anthem", 0, 0.3)), (("horn", 0, 1.0), ("lead", 12, 0.5)),
             ("hoover", "X...X...X.X.X.X.", "R", 4, 1.8), TIMBALES, SNARES, suits=("synth", "brass", "electric guitar")),
        Cast("orchestra: strings, choir and hits", (("strings", 0, 0.8), ("fiddle", 12, 0.5), ("lead", 0, 0.7)), (("trumpet", 0, 0.9), ("lead", 0, 0.6), ("lead", 12, 0.4)),
             ("orchhit", "X...X...X.X.X...", "R", 3, 2), TIMBALES, SNARES, suits=("strings", "piano", "flute", "acoustic guitar")),
        Cast("rave hoover and bells", (("hoover", 0, 1.0), ("lead", 12, 0.5)), (("bell", 0, 0.9), ("lead", 0, 0.8)),
             ("stab", "X..X..X...X.X...", "C", 4, 1.2), COWS, SHOT, suits=("organ", "bells", "electric piano", "banjo", "slide guitar")),
    ),
    "dubstep": (
        Cast("talking growls", (("lead", 0, 1.0), ("chip", 0, 0.3)), (("growl", -12, 1.0), ("lead", 12, 0.3)),
             ("growl", "X.X.X..X..XXX.X.", "RR8R5R", 2, 1.1), COWS, SHOT, suits=("synth", "electric guitar", "electric piano")),
        Cast("horns and orchestra", (("horn", 0, 1.0), ("lead", 0, 0.3)), (("strings", 0, 0.8), ("growl", -12, 0.7)),
             ("orchhit", "X.....X...X.....", "R", 3, 2.5), TIMBALES, suits=("brass", "strings", "piano", "organ")),
        Cast("music box against the machines", (("kalimba", 0, 1.0), ("bell", 0, 0.6)), (("talk", 0, 1.0), ("kalimba", 12, 0.5)),
             ("growl", "X..XX.X...X.XXX.", "R8RR5R", 2, 1.1), BELLS, SHOT, suits=("bells", "flute", "acoustic guitar", "banjo", "slide guitar")),
    ),
    "dnb": (
        Cast("piano roller with trumpets", (("softlead", 0, 1.0), ("pluck", 0, 0.6)), (("trumpet", 0, 0.9), ("piano", 12, 0.5)),
             ("stab", "..X..X....X.....", "J", 4, 1.5), CONGAS, SNARES, suits=("piano", "brass", "synth")),
        Cast("liquid: electric piano, vibes and sax", (("vibes", 0, 1.0), ("rhodes", 0, 0.7)), (("sax", 0, 1.0), ("vibes", 12, 0.3)),
             ("rhodes", "..X..X....X..X..", "J", 4, 2), BONGOS, SNARES, ("rhodes", 4, 2.2), ("electric piano", "acoustic guitar", "flute", "bells", "slide guitar")),
        Cast("jungle: hoover and orchestra hits", (("hoover", 0, 0.9), ("pluck", 0, 0.6)), (("strings", 0, 0.8), ("lead", 0, 0.5)),
             ("orchhit", "X..X......X.....", "R", 3, 2), BELLS, SHOT, suits=("strings", "organ", "electric guitar", "banjo")),
    ),
    "future_bass": (
        Cast("bells and talk-box", (("bell", 0, 1.0), ("chip", 0, 0.35)), (("talk", 0, 1.0), ("bell", 12, 0.4)),
             ("chip", "xxx.xxx.xxx.xxx.", "A", 5, 0.8), COWS, SNARES, suits=("synth", "electric piano", "bells")),
        Cast("kalimba and flute", (("kalimba", 0, 1.0), ("marimba", 0, 0.6)), (("flute", 0, 1.0), ("softlead", 0, 0.5)),
             ("marimba", "x.xxx.xxx.x.x.xx", "A", 5, 1), BONGOS, ("bongo", "........x.xxXxxx"), suits=("flute", "acoustic guitar", "banjo", "slide guitar", "strings")),
        Cast("guitar and brass", (("guitar", 0, 1.0), ("bell", 0, 0.4)), (("horn", 0, 0.9), ("guitar", 12, 0.5)),
             ("brass", "X..X..X...X.X...", "C", 4, 1.5), TIMBALES, SNARES, suits=("electric guitar", "brass", "piano", "organ")),
    ),
    "ukgarage": (
        Cast("organ garage with a talk-box", (("softlead", 0, 1.0), ("pluck", 0, 0.7)), (("talk", 0, 1.0), ("pluck", 12, 0.3)),
             ("stab", "..X..X.....X..X.", "J", 4, 1), BONGOS, ("rim", "........x.xxx.xx"), suits=("organ", "synth", "electric guitar")),
        Cast("vibes and sax", (("vibes", 0, 1.0), ("pluck", 0, 0.5)), (("sax", 0, 1.0),),
             ("rhodes", "..X..X.....X..X.", "J", 4, 1.5), CONGAS, ("conga", "........x.xxx.xx"), ("rhodes", 4, 1.4), ("electric piano", "piano", "brass", "bells")),
        Cast("plucked strings and trumpets", (("guitar", 0, 1.0), ("pluck", 0, 0.5)), (("trumpet", 0, 0.9), ("strings", 12, 0.4)),
             ("strings", "X.X.X.....X.X...", "J", 4, 1.2), BELLS, ("bongo", "........x.xxx.xx"), suits=("strings", "flute", "acoustic guitar", "banjo", "slide guitar")),
    ),
    "jersey_club": (
        Cast("bells and horns", (("bell", 0, 1.0), ("pluck", 0, 0.6)), (("horn", 0, 1.0), ("bell", 12, 0.3)),
             ("orchhit", "X..X..X.........", "R", 3, 1.5), COWS, SHOT, suits=("synth", "brass", "piano")),
        Cast("steel drums and kalimba", (("steelpan", 0, 1.0), ("kalimba", 12, 0.5)), (("flute", 0, 0.9), ("steelpan", 0, 0.5)),
             ("marimba", "x..x..x...x.x...", "A", 5, 1), BONGOS, ("bongo", "........x.xxXxxx"), suits=("bells", "flute", "acoustic guitar", "banjo", "slide guitar")),
        Cast("talk-box and funk guitar", (("talk", 0, 1.0), ("pluck", 0, 0.5)), (("sax", 0, 0.9), ("talk", 12, 0.3)),
             ("funk", "x.xx.xX.x.xx.xX.", "J", 3, 1), TIMBALES, ("timbale", "........x.xxXxxx"), suits=("electric guitar", "electric piano", "organ", "strings")),
    ),
    "synthwave": (
        Cast("neon lead and a sax", (("lead", 0, 1.0), ("softlead", -12, 0.5)), (("sax", 0, 1.0), ("lead", 12, 0.25)),
             ("orchhit", "X.....X.........", "R", 3, 3), TIMBALES, suits=("synth", "brass", "piano")),
        Cast("arena guitar", (("guitar", 0, 1.0), ("lead", 0, 0.5)), (("slide", 0, 1.0), ("guitar", -12, 0.5)),
             ("brass", "X.....X...X.....", "C", 4, 3), COWS, suits=("electric guitar", "acoustic guitar", "slide guitar", "banjo", "organ")),
        Cast("glass bells and strings", (("bell", 0, 1.0), ("lead", 0, 0.5)), (("strings", 0, 0.8), ("softlead", 0, 0.6)),
             ("vibes", "x.x.x.x.x.x.x.x.", "A", 5, 2), CONGAS, suits=("bells", "strings", "electric piano", "flute")),
    ),
    "chiptune": (
        Cast("two consoles", (("chip", 0, 1.0),), (("lead", 0, 0.9), ("chip", 12, 0.4)), ("chip", "xxxxxxxxxxxxxxxx", "A", 5, 0.8), COWS, SHOT),
    ),
}


def pick(genre: str, main: str | None, second: str | None, song: int, take: int = 0) -> int:
    """Which line-up suits a song: the one that goes with its instruments, or one of them by the song's own number,
    so that a song always gets the same. take: how many steps further round, for somebody who wants another."""
    casts = CASTS.get(genre)
    if not casts:
        return 0
    first = next((i for x in (main, second) if x for i, c in enumerate(casts) if x in c.suits), song % len(casts))
    return (first + take) % len(casts)


def cast_of(genre: str, index: int) -> Cast | None:
    casts = CASTS.get(genre)
    return casts[index % len(casts)] if casts else None
