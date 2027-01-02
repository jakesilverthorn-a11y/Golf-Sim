# How DJs build a remix: what we learned, and the pattern to follow

Written 31 December 2026, before any of it was in the app; "ours" below means the app before that day's rebuild. Two kinds of evidence, kept apart:
**measured** (taken apart with our own tools) and **read** (articles and papers, linked). Measured: six remixes or dance songs, five of them beside
their originals (FERDYN's "Hot N Cold", Kygo's "Often", Cedric Gervais's "Young and Beautiful", VAVO & DLAY's "We Got History", DJ Tropical's "My Heart Will Go On"),
Zedd's "Clarity" itself, and the eleven clearest drops of two DJ sets (Country EDM Party Mix 8, Two Friends Big Bootie 15): **23 drops** in all.
Drops of one song resemble each other, so that is fewer than 23 independent examples. Nothing here was judged by ear.
The set drops were picked *because* the bass leaves and comes back, so they cannot prove that it should.

## 1. What was wrong with our remixes

The listener's words first, then what the measurements said.

| Heard | Measured | Pros | Ours |
|---|---|---|---|
| "it sounds like it's only vocals" at the start | sung moments in the first verse where everything else is 6 dB or more under the voice | originals 0, 0, 0, 2 and 14% (My Heart Will Go On, a ballad, 51%); VAVO 0, FERDYN 10, Kygo 20, DJ Tropical 33, Gervais 35% | Clarity **62%**, Often **45%** (band 15 dB under for half a minute) |
| same | median length of a stretch without bass | 6 to 19 s | **66 s** (EDM, tech house) |
| Clarity "already had a drop with guys singing" | how often its chant (1:09 to 1:36, no words) is used in our remix | it *is* the drop, 16 bars | **never**; one passage of the chorus (0:55 to 1:06) loops through both drops |
| "great build up" | what plays in the build | the whole chorus, over bass and chords, nothing thinned out | short lines, band 17 dB down, no bass |
| "random instruments", "all the same" | chord hits that fall *between* the beats, per bar of the drop | 2 to 3; 22 of 23 drops have them, and none repeats one beat | **0**; two of our three drops play `..X. ..X. ..X. ..X.` and nothing else |
| "drops aren't as good" | the drop's music at 1-4 kHz, against the whole, singer on top | -19 dB (middle half -21 to -15) | -23 to -29: dull where a riff bites. Below 1 kHz we match |
| the drop does not lift | music above 150 Hz / bass under 120 Hz, bars 8 to 3 before the drop | -12 / -12 dB (single songs), -8 / -15 (sets) | **-19 / -35**: thin, and hardly any bass |

*Corrected:* an earlier version said our drops were 6 to 15 dB emptier and too alike from bar to bar. Both were wrong. Our bass is sorted with the band when a song is taken
apart, which hid the chords; and the sets' drops repeat as much as ours (0.8). The rhythm and the bars before the drop are the real gaps.

**Two causes in the code.** (1) `words.listen` runs a *speech* filter (`vad_filter=True`) that throws loud, layered singing away: Clarity has
no words from 0:53 to 2:05 and none after 2:30, i.e. no chorus at all. Over seven songs the filter leaves
**59%** of the singing with words, and **92%** without it (My Heart Will Go On 19 and 85%, Clarity 27 and 81%, Hot N Cold 73 and 98%), with about 10 of 2,000 words put where nobody sings (`research/deaf.py`). (2) `SCENES` gives the first half of a verse one soft instrument and turns the song's band down to 20-55%.

## 2. The shared pattern

1. **The chorus is where the drop is.** Either it is sung right before the drop and *is* the build (Zedd, Gervais, FERDYN, DJ Tropical), or it is sung *on* the drop (VAVO, FERDYN, later drops of Kygo and Zedd).
   FERDYN, Kygo and VAVO do both in a row: once without the beat, then again with it.
2. **Whole passages, never one line looped.** Original order, line by line, except Kygo, who moves whole passages. Pitch 0 or +1. Speed: Gervais +9%, Kygo +19%, VAVO **+22%** (98 to 120).
3. **What comes before the drop is full.** Everything else together is as loud as the voice (middle values -0.4, -0.6 and -0.1 dB), 1 to 5% of sung moments bare. Music above 150 Hz is as loud before the drop as in it (sets: -7 before, -8 in it).
4. **The drop is the bass and the drums arriving.** Bass under 120 Hz goes from -12 or -15 to -6 dB, drums from -14 to -5. Above 300 Hz the drop is *no louder* than what came before (-1 dB in songs, -2 to -3.5 in the sets).
   In the last two bars the bass leaves.
5. **The riff makes room for the singer.** Singer on the drop (14 drops): music -10.5 dB, and dark, -19 at 1-4 kHz. Singer away (9 drops): music -7, and bright, -12.5. (Voice against 1-4 kHz: rank correlation -0.66, p < 0.001.)
6. **The riff is new, the singer is not.** No drop's riff matched its original clearly better than luck does (never by more than 0.06), while the singers do: VAVO 0.92 against 0.58, Gervais 0.88 against 0.57, FERDYN 0.61 against 0.52 (`research/quote.py`). The song's own chords stay (Gervais: exactly).
7. **The riff has its own rhythm**, 6 to 8 hits a bar, mostly off the beat, several between the beats, different in the second half of the bar:
   Clarity `.XX. .Xx. .Xx. .Xx.`, VAVO `x.x. ..xx ..X. .x..`, Gervais `x.Xx .x.X .X.. x.X.`, a Country EDM drop `...X ..X. .X.. ..X.`. The bass has a rhythm of its own too.

### Six ways to do it (bars)

| Plan | Before the first drop | Drop | Use when |
|---|---|---|---|
| **VAVO** (straight in) | verse 16 from the first second, piano and synth at the voice's level, a few drums from bar 12, bass out for two bars; drop at 0:32 | **the chorus itself, 16**, voice -8 under the whole; the beat stays for verse two; breakdown 16 = the whole chorus again over the song's steel guitar; last drop = the chorus again | country, pop and party songs with a chorus everyone sings. Short: 2:11 |
| **FERDYN** (sing-along) | verse 16 (bass and groove from bar 8), whole chorus 16 over a light groove; 0:58 | 16: the same chorus again from beat one, -11 | the same, with a longer run-up |
| **Gervais** (riff) | drums and riff 8, held chords 8, verse 16, whole chorus 16 with bass and light drums; 1:24 | 16: riff alone 4, last hook line 4, a wordless "ah" on repeat 8 | a big sung chorus, a slow or sad song |
| **DJ Tropical** (riff, then singer) | verse and chorus 32 over chords, soft claps from bar 8; 0:59 | 8 of a bright new riff **without the singer**, then 16 of the next sung passage over the same beat | ballads |
| **Zedd** (own drop) | intro 4, verse 16, pre-chorus 8, chorus 8; 1:09 | **16 of chant over the chord riff, then 8 of the chorus over the same beat** | the song already is a dance song, or has a wordless voice hook |
| **Kygo** (melody) | 2-4 of air, **the drop's riff for 4 bars**, the song's strongest lines 8, build 4; 1:00 | short, 4-8, riff with chopped voice; later drops carry the chorus on top | mellow or slow songs, tropical |

The voice in "My Heart Will Go On" is not the original recording (0.71 alike, luck gives 0.69), so it says how to build a ballad remix but nothing about treating a real singer.

## 3. The order of work

Remixers write the fullest part first and take things away: Sound On Sound's Simon Langford starts
["with the most musically complex part of the track (often the chorus)"](https://www.soundonsound.com/techniques/remix-business-part-2) and works back to verse, intro and ending.
So a verse is the drop minus parts, never a separate little arrangement.

1. **Listen.** Tempo, key, chords, sections, words (speech filter off), and the *signatures*, at most three:
   the hook line; a wordless voice that repeats; an instrumental riff. Does the song have its own drop already?
2. **Decide what stays.** ["Keep the recognizable hook and rebuild everything else"](https://musicproductionwiki.com/articles/how-to-make-a-remix). A signature that is a wordless voice or a famous riff belongs *in the drop*.
   If the song is a dance song, change the beat, bass and sounds around its drop and keep its shape.
3. **Pick the plan** (table above) from the song, then the style's kit (section 5).
4. **Write the drop:** kick, clap, bass, and *one* chord or riff part with its own rhythm (rule 7), dark if the singer stays and bright if not (rule 5), plus the signature.
5. **Subtract backwards:** chorus = drop minus the big kick and riff; verse = chorus minus drums; intro = verse minus the singer, plus a taste of the riff.
6. **Check against section 6**, then listen.

## 4. Section by section

- **Intro.** Never bare: [drums or a filtered loop plus one teasing element](https://musicproductionwiki.com/articles/how-to-make-a-remix), [something new every 4 to 8 bars](https://mixelite.com/blog/edm-song-structure/). Play the drop's riff softly or in full (Kygo: 0.89 alike to his drop, at 0:12).
- **Verse.** Chords filling 120 Hz to 1 kHz from its first bar, at the voice's level. In four of six the singer starts within the first four bars. Bass and a light groove by bar 8 to 12. Room for the voice at 1-4 kHz, not silence.
- **Chorus as build.** Bass stays, drums grow, everything opens up. In the last 4 to 8 bars: [snare 1/4, 1/8, 1/16](https://djjeffdesantis.com/knowledge-base/anatomy-of-a-drop/), risers that get louder, kick out for the last bar or two, a beat of air or one word.
- **Why that works.** Solberg & Dibben ([2019](https://eprints.whiterose.ac.uk/id/eprint/145911/1/Solberg&Dibben2019.pdf)) measured skin response of 24 listeners: highest at the drop. The strongest of their four tracks (Madeon, "Icarus") had the *shortest* run-up (32 s; the others 62-97), the only breakdown that really
  contrasted, long risers with growing volume, and a drum roll ending in five off-beat hits. Solberg ([2014](https://dj.dancecult.net/index.php/dancecult/article/download/451/457)) adds the bass and kick leaving and coming back.
- **Drop.** 16 bars, in two halves: the idea, then the idea plus one thing. Hits between the beats, not only on or off them: *some* syncopation makes people want to move, [none or a lot does less](https://pmc.ncbi.nlm.nih.gov/articles/PMC4165312) (a later movement study only partly agrees).
  A ready pattern to start from is the double tresillo, [16 steps split 3:3:3:3:2:2](https://soundquest.net/rhythm/r-1/clave-and-tresillo/2/): `X..X ..X. .X.. X.X.`
- **After it.** Two bars of tail, then a verse that is full again. Second drop: [one thing changed](https://mixelite.com/blog/edm-song-structure/), as long or longer.
- **Where a section may start.** On the first beat of a four-bar group: [a published cue-point finder](https://arxiv.org/pdf/2007.08411) built on that rule and on "something new must happen here" was right 86% of the time.
- **Tempo.** [Up to 10% is safe, 30% is a chipmunk; slowing "will sap the energy"](https://www.soundonsound.com/techniques/remix-business-part-3). Pitch: [two or three semitones at most](https://musicproductionwiki.com/articles/how-to-make-a-remix).
- **Chords.** Keep them, move to the relative minor or major, or write new ones that contain the notes she holds. Gervais and FERDYN stayed close to the song's own.

## 5. The kit for each style (read, not measured, unless marked)

| Style | Tempo | Drums | Bass | Chords and hook |
|---|---|---|---|---|
| [House](https://www.edmprod.com/how-to-make-house-music/) | 120-130 | kick on 4, clap 2 and 4, hat between beats, swing | off-beat, syncopated | organ or piano 7ths and 9ths; sampled vocal line |
| [Tech house](https://www.attackmagazine.com/technique/beat-dissected/naughty-tech-house/) | 123-126 | swing 55-65%, a second, syncopated snare | short, dark, filtered pluck, pumping hard | nothing found: measure it |
| [Progressive](https://www.myloops.net/creating-progressive-house-builds-and-drops) | 122-128 | steady kick, 1/8 hats 90/110, 1/16 shaker | sub on the chord, moving 1/16 mid bass | pluck on the chords, 3-layer saw lead; the breakdown plays the drop's chords first |
| [Future bass](https://www.edmprod.com/how-to-make-future-bass/) | 145-160 | half-time: kick 1, snare 3 | saw and sine under the chords | wide swelling chords, short lead, second lead after 16 bars |
| [Dubstep](https://www.edmprod.com/how-to-make-dubstep/) | 140 | two-step, clap and rim, shuffled shaker | the lead: wobble on dotted 1/8, chopped mid bass at phrase ends | nothing found |
| [Drum and bass](https://www.edmprod.com/how-to-make-drum-and-bass/) | 174 | kick and snare with shuffled ghost hits | sub or reese | soulful chords (liquid) or pop chords and a catchy tune (dancefloor) |
| [Hardstyle](https://www.edmprod.com/how-to-make-hardstyle/) | 140-150 | distorted kick, tuned to follow the melody | mostly that kick | simple uplifting saw melody, chords in the same rhythm |
| [Trance](https://www.soundonsound.com/techniques/remix-business-part-2) | 130-140 | nothing found | clean sub with mid basses above it | long chords against driving arpeggios |
| [Tropical](https://feelyoursound.com/tropical-house/) | 100-120 (Kygo 80, measured) | light, not much weight on the beat | same 16-step rhythm as the chords | piano and pluck with octave jumps, flute, steel drum, marimba |

| Country EDM (tempo measured, [recipe read](https://www.musicradar.com/how-to/country-style-edm)) | VAVO 120; set 128-130 | kick, clap, shaker, ride on every beat | root notes in sixteenths | strummed guitar alone in the intro, piano on the off-beats, strings and guitar in the breakdown; in the drop a big saw doubles the guitar's hook |

Country, measured: slide or steel guitar is heard in VAVO's breakdown (0.41) and only synth in the drop; the recognizer hears no country instrument in the set's drops but one faint banjo.
So the song's guitar belongs in the intro, verse and breakdown. Dee Jay Silver keeps the original band: ["I want to keep Country Country"](https://www.littlerebellionmusic.com/blog/the-rise-of-the-country-dj-country-is-in-the-digital-age/).
The recognizer is unsure of itself in busy music, so this is a hint.

Gaps: nothing solid was found on tropical drums. MusicTech, EDM.com, Billboard and We Rave You refuse automated readers. YouTube tutorials could not be read. Two Friends' interviews explain song choice (familiar songs, much trial and error), not technique.

## 6. The checks a remix must pass before anyone hears it

1. Sung moments left bare before the first drop: under 20%, and everything else within 3 dB of the voice (`research/fill.py`, `drops.py`).
2. No stretch without bass longer than about 30 s, except one real breakdown.
3. The first drop has the chorus right before it or on it, whole and in order (`research/trace.py`).
4. No sung line comes more than twice in one drop.
5. A wordless voice hook in the original (no words, 0.55+ alike to four bars earlier, 8 bars or more in a row) is in the drop (`research/chant.py`; Clarity 38 such bars, others 2 to 5 scattered).
6. The riff hits between the beats at least twice a bar and does not repeat one beat (`research/drops.py`).
7. Singer on the drop: music -6 to -16 dB, 1-4 kHz -15 to -21. Singer away: music -5 to -8, 1-4 kHz around -12.
8. Bars 8 to 3 before the drop: music above 150 Hz no lower than -14 dB, bass under 120 Hz no lower than -20.
9. Words found for at least 80% of the singing (`research/deaf.py`).

10. The drop has the song's chords, both of them where it changes inside a bar, **on the eighth where the song changes**, and a wordless drop comes from the bars right after the chorus, uncut.
11. `research/card.py`: no `*` in tone, bass and "before it" for a festival style.
12. In sixteenths, a drop's music above 150 Hz falls 8 to 19 dB between its hits, no more; the kick has at least 6 dB less between 150 Hz and 1 kHz than under 100 Hz; the bass stays 2 to 10 dB under the kick.

## 7. The second round: 101 professional drops (1 January 2027)

The first round compared 23 drops. This one measured **every clear drop of both sets, 101**, as finished mixes (`research/card.py`, figures in `research/pros.json`), and took
**58** of them apart with the separator our own renders went through. Middle values, with the range eight in ten fall in. Nothing was judged by ear.

| In the drop | Pros | Ours before | What it means |
|---|---|---|---|
| bass, emptiest sixteenth of a beat | -6 dB (-12 to -3) | **-27** | our bass stopped between hits; theirs is *held* and only steps back for the kick |
| the same notes come back after 4 / 8 bars (taken apart) | 0.65 / 0.71 alike | 8 bars: **0.1** in We Got History | one chord loop runs under the whole drop, whatever the song does over it |
| the riff's rhythm against four bars earlier | 0.8 | **0.1 to 0.4** | we turned the riff round in bars 5 to 7, which made it sound made up |
| riff hits in a bar | 5.4 (4.0 to 7.4) | 6.5 to 7.4 | fewer hits, each one clearer |
| music at 1-4 kHz, against the whole | -14 dB (-19 to -11) | -19 to -23 | dull: the riff did not bite |
| middle of the music's notes | E5 to G5 | C#5 to D#5 | theirs plays higher |
| clap, against the whole | -24 dB (-37 to -14) | **-10 to -13** | our clap was far too loud and covered riff and words |
| voice, 2-8 kHz against 200-1000 Hz | -7.6 dB (-11.5 to -3) | -2 | our singer was sharper than any of theirs in a drop |
| 500 Hz to 2 kHz, against the whole | -10 and -12 dB | -13.5 and -15 | our finishing (`PARTY_TONE`) pulled the middle out |
| eight bars before the drop, against it | -2 dB (-4.4 to +3) | **-7** | the step into the drop was too big. The bass is what leaves: -8, -12, then -17 dB in the last two bars |
| bar 8 | the whole loses 0.2 dB, the middle *gains* 1 | lost 2 | the riff runs through; at most the last beat is a fill (4 in 10 drops lose the bass there) |
| bars 9 to 16 against 1 to 8 | middle and air +1 to +1.4 dB | 0 | the second half opens up a little |

**VAVO and We Got History.** The chorus is 12 bars: a loop of two bars (A minor/G, F/C), then a tail that hangs on other chords. VAVO keeps the two-bar loop under all
16 bars and lets the singer go on over it in the song's order. Ours followed the song into the tail and then looped the tail. Holding the loop rubs no more against the singing (0.203 both ways).

**So a drop is:** one loop of two or four bars, held; a bass on its roots that never stops; a riff of five or six hits that says the same thing four times with a small answer in the
fourth bar; a top note that agrees with what is being sung (`remix.top_line`); everything a little brighter and the clap softer than feels natural when building it.

**When the chords change (2 January 2027).** A bar that holds two chords need not change in its middle. Counted in eighths, We Got History's loop is A minor for 3 and G for 5,
then F for 3 and C for 5; VAVO's bass plays exactly that. We changed after 4 and 4, so a riff with a hit on the fourth eighth played A minor against the song's G, once in every bar: the
"not aligned with the song" that was left after the chords themselves were right. Seven songs measured, each change learnt from half of its repeats and tried on the others:
better in six, the same in the seventh. The next chord comes an eighth early in most changes of Clarity and half of Hot N Cold's, never in Young and Beautiful.
The detector gave the right answer on nine made-up songs with a known one. In the app: `analysis._push`, `Chord.cut`, `Chord.early`, `look_ahead`.

**VAVO's drop beside ours, both taken apart the same way.** Of 54 figures our country drop has one and our EDM drop two outside what eight in ten pros do; VAVO's own has fourteen (a bare, dry drop, and a good one: the range is a guide, not a goal). What still differed: the singer is a
bigger part of theirs (-8 dB against the whole, pros -9, ours -10 to -11, now 1 dB up), and our loop came back too exactly (0.87 alike after two bars and 0.97 after eight; pros 0.60 and 0.92 at most in nine of ten).
So the tune on top of the riff is another one from the ninth bar on.

Read, and in line with it: [the same idea repeated, three times and then an answer; the bass leaves the kick its first sixteenth](https://www.musicradar.com/how-to/make-a-killer-drop);
[one idea people remember](https://loststoriesacademy.com/blogs-and-tutorials/the-secret-to-writing-drops-that-people-actually-remember); [a short motif, repeated with slight changes, strong notes on chord tones](https://www.edmprod.com/ultimate-melody-guide/);
[second half: same chords plus a layer](https://www.edmprod.com/the-three-ways-to-write-a-drop-a-songwriters-guide-to-the-loop-trap/); [the kick takes 6 to 9 dB out of the bass](https://theghostproduction.com/festival-edm-bigger-drop-session/), not more;
[a lead in the centre with wide layers and an octave around it](https://www.native-instruments.com/blogs/blog/how-to-layer-leads).

*Corrected on the way:* we first reported that our off-beat hats were far too quiet. They are not. Our renders had been taken apart at a lower quality (22 kHz, mono) than the pros', and
that lost them. Compare only what went through the same steps, and check any big gap inside our own mixer before believing it.

*Limits:* both sets are festival and country EDM for a big crowd, and mixed by DJs, often two songs at once. Tech house and techno are meant to be darker and barer than this table.

## 8. How to repeat the measurements

`python research/card.py MIX.mp3 SECOND BPM` puts one drop beside the 101 and marks what sticks out (`*` outside what eight in ten do). It takes seconds and needs nothing taken apart: run it on every new remix.
From any folder: `python research/sep.py song.mp3 NAME` takes a song apart once into `learn/`; the other scripts read that.
`trace.py ORIGINAL REMIX BPM SPEEDS LOW HIGH` says, for every two bars, which moment of the original the singing is from
(`trace.py o_yb r_yb 126 1.06,1.086,1.11 -1 2`); trust it above about 0.8 sure: another singer's version of the same song reaches 0.7. `drops.py` puts any number of drops side by side. Never commit `learn/` or any song.
