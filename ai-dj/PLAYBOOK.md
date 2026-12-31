# How DJs build a remix: what we learned, and the pattern to follow

Written 31 December 2026, before any of it is in the app. Two kinds of evidence, kept apart:
**measured** (taken apart with our own tools: Zedd's "Clarity", FERDYN's "Hot N Cold", Kygo's "Often", Cedric Gervais's
"Young and Beautiful", each remix beside its original, plus two DJ sets) and **read** (articles and papers, linked).
Four songs are a small sample: a rule that all four share is strong, one that a single song shows is a hint.
Nothing here was judged by ear.

## 1. What was wrong with our remixes

The listener's words first, then what the measurements said.

| Heard | Measured | Pros | Ours |
|---|---|---|---|
| "it sounds like it's only vocals" at the start | sung moments in the first verse where everything else is 6 dB or more under the voice | originals 0, 0, 2 and 14%; FERDYN 10, Kygo 20, Gervais 35% | Clarity **62%**, Often **45%** (band 15 dB under for half a minute) |
| same | median length of a stretch without bass | 8 to 19 s | **66 s** (EDM, tech house) |
| Clarity "already had a drop with guys singing" | how often its chant (1:09 to 1:36, no words) is used in our remix | it *is* the drop, 16 bars | **never**; one passage of the chorus (0:55 to 1:06) loops through both drops |
| "great build up" | what plays in the build | the whole chorus, over bass and chords, nothing thinned out | short lines, band 17 dB down, no bass |
| "drops aren't as good" | the drop's chord part above 130 Hz, against its own total | Clarity -7 -5 -9 -15 dB per octave, FERDYN (the leanest) -9 -10 -14 -21 | -13 -14 -20 -30: 4 to 9 dB emptier than the leanest, 6 to 15 than Clarity. "Too many instruments" had been answered by removing the music |

**Two causes in the code.** (1) `words.listen` runs a *speech* filter (`vad_filter=True`) that throws loud, layered singing away: Clarity has
no words from 0:53 to 2:05 and none after 2:30, i.e. no chorus at all. Off, the same model finds 50 words instead of 10 there, and 113 instead
of 11 in FERDYN's. (2) `SCENES` gives the first half of a verse one soft instrument and turns the song's band down to 20-55%.

## 2. The shared pattern

1. **The full chorus is heard before the drop** (Zedd, Gervais, FERDYN; Kygo saves it for his second drop). It is the build: 8 to 16 bars, in the original order, over bass, chords and light drums.
2. **The drop answers it** with one strong musical idea and little singing: a riff, a wordless voice, or one hook line.
3. The singer comes in **whole passages, never one line looped** through a drop. Gervais and FERDYN keep the original order; Kygo moves whole passages. Speed +0 to 9% (Kygo +19%, from 67 BPM), pitch 0 or +1.
4. **The verse is full.** Everything else together is about as loud as the voice (0 to 3 dB under); in the chorus before the drop from 2 dB under (Clarity) to 4 dB over (Gervais).
5. Above 300 Hz the parts without bass are nearly as loud as the drops (DJ sets: 0 and +1 dB apart, FERDYN +1, Kygo +3, Clarity +4, Gervais +6).
   The drop is big because **kick and bass arrive**, not because what came before was thin.

### Four ways to do it (bars)

| Plan | Before the drop | Drop | Use when |
|---|---|---|---|
| **Zedd** (own drop) | intro 4, verse 16, pre-chorus 8, chorus 8 | **16 of chant over the chord riff, then 8 of the chorus sung over the same beat** | the song already is a dance song, or has a wordless voice hook |
| **Gervais** (riff) | drums and riff 8-10, held chords 8, verse 16, whole chorus 16 with bass and light drums | 16: riff alone 4, last hook line 4, a wordless "ah" on repeat 8. The last drop is longer | a big sung chorus, a slow or sad song |
| **FERDYN** (sing-along) | verse 16 (bass and groove from bar 8), whole chorus 16 over a light groove | 16: the same chorus again from beat one, 11-13 dB under the whole | a party song everyone knows |
| **Kygo** (melody) | 2-4 of air, **the drop's riff for 4 bars**, then straight to the song's strongest lines 8, build 4 | short, 4-8 bars, riff with chopped voice; later drops carry the chorus on top | mellow or slow songs, tropical |

## 3. The order of work

Remixers write the fullest part first and take things away: Sound On Sound's Simon Langford starts
["with the most musically complex part of the track (often the chorus)"](https://www.soundonsound.com/techniques/remix-business-part-2) and works back to verse, intro and ending.
So a verse is the drop minus parts, never a separate little arrangement.

1. **Listen.** Tempo, key, chords, sections, words (speech filter off), and the *signatures*, at most three:
   the hook line; a wordless voice that repeats; an instrumental riff. Does the song have its own drop already?
2. **Decide what stays.** ["Keep the recognizable hook and rebuild everything else"](https://musicproductionwiki.com/articles/how-to-make-a-remix). A signature that is a wordless voice or a famous riff belongs *in the drop*.
   If the song is a dance song, change the beat, bass and sounds around its drop and keep its shape.
3. **Pick the plan** (table above) from the song, then the style's kit (section 5).
4. **Write the drop:** kick, clap, bass, and *one* big chord or riff part that fills 120 Hz to 4 kHz, plus the signature.
5. **Subtract backwards:** chorus = drop minus the big kick and riff; verse = chorus minus drums; intro = verse minus the singer, plus a taste of the riff.
6. **Check against section 6**, then listen.

## 4. Section by section

- **Intro.** Never bare: [drums or a filtered loop plus one teasing element](https://musicproductionwiki.com/articles/how-to-make-a-remix), [something new every 4 to 8 bars](https://mixelite.com/blog/edm-song-structure/). Play the drop's riff softly or in full (Kygo: 0.89 alike to his drop, at 0:12).
- **Verse.** Chords filling 120 Hz to 1 kHz from its first bar, at the voice's level. Bass and a light groove by bar 8. Room for the voice at 1-4 kHz, not silence.
- **Chorus as build.** Bass stays, drums grow, everything opens up. In the last 4 to 8 bars: [snare 1/4, 1/8, 1/16](https://djjeffdesantis.com/knowledge-base/anatomy-of-a-drop/), risers that get louder, kick out for the last bar or two, a beat of air or one word.
- **Why that works.** Solberg & Dibben ([2019](https://eprints.whiterose.ac.uk/id/eprint/145911/1/Solberg&Dibben2019.pdf)) measured skin response of 24 listeners: highest at the drop. The strongest of their four tracks (Madeon, "Icarus") had the *shortest* run-up (32 s; the others 62-97), the only breakdown that really
  contrasted, long risers with growing volume, and a drum roll ending in five off-beat hits. Solberg ([2014](https://dj.dancecult.net/index.php/dancecult/article/download/451/457)) adds the bass and kick leaving and coming back.
- **Drop.** 16 bars, in two halves: the idea, then the idea plus one thing. Hits between the beats, not only on or off them: *some* syncopation makes people want to move, [none or a lot does less](https://pmc.ncbi.nlm.nih.gov/articles/PMC4165312) (a later movement study only partly agrees).
  Bars should be about 0.55-0.70 alike to the one four before (ours 0.80-0.88: too much the same).
- **After it.** Two bars of tail, then a verse that is full again. Second drop: [one thing changed](https://mixelite.com/blog/edm-song-structure/), as long or longer.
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

Gaps: nothing solid was found on country EDM's sounds or tropical drums; the listener's Country EDM set is the better source and should be
separated drop by drop. YouTube tutorials could not be read. Two Friends' interviews explain song choice (familiar songs, much trial and error), not technique.

## 6. The checks a remix must pass before anyone hears it

1. Sung moments left bare in the first verse: under 20% (`research/fill.py`).
2. No stretch without bass longer than about 30 s, except one real breakdown.
3. The whole chorus is heard, in order, before the first drop (`research/trace.py`).
4. No sung line comes more than twice in one drop.
5. A wordless voice hook in the original (no words, 0.55+ alike to four bars earlier, 8 bars or more in a row) is in the drop (`research/chant.py`; Clarity 38 such bars, others 2 to 5 scattered).
6. The drop's chord part above 130 Hz is within 4 dB of the references, octave by octave (`research/riff.py`).
7. The drop's riff was heard earlier in the song.
8. The parts without bass are at most 4 dB under the drop above 300 Hz.

## 7. How to repeat the measurements

From any folder: `python research/sep.py song.mp3 NAME` takes a song apart once into `learn/`; the other scripts read that.
`trace.py ORIGINAL REMIX BPM SPEEDS LOW HIGH` says, for every two bars, which moment of the original the singing is from
(`trace.py o_yb r_yb 126 1.06,1.086,1.11 -1 2`); trust it above about 0.7 sure. Never commit `learn/` or any song.
