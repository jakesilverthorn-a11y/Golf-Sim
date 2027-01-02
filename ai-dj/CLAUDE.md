# AI DJ: notes for whoever works on this next

A desktop app (Windows first) that turns a song into a remix: genre, tempo, voice, instruments,
effects. Python package `djai`; `README.md` explains what it does and has the code map;
`ROADMAP.md` has what is done, what is next and what listeners said.

## Commands

```bash
pip install -e ".[dev]"                                # needs ffmpeg
OMP_NUM_THREADS=1 python -m pytest -q -n 4 tests       # about 4 minutes, offline, no keys
python -m djai.desktop --self-test                     # what a packaged build must be able to do
djai transform song.mp3 -g avicii -o out.mp3
```

## How the sound is decided

- **Read `PLAYBOOK.md` before changing any arrangement.** It is what 23 pro drops, five remixes measured beside their originals and the reading
  say, with the pattern to follow and the checks a remix must pass. Where it disagrees with a note below, the playbook is newer.
- Real songs beat test tones. Judge a change on a full song with singing, by measuring: level per
  section, voice against band, beats heard against the grid, bass energy, the ending.
- Measurements are not listening. Say "measured", never "sounds good"; the user's ears decide.
- New styles come from published breakdowns or a measured reference, not from guesses. Copy how a
  style is built, never a particular song's melody or recording.
- **The playbook is in the app since 31 December 2026** (dance styles, not tropical): `remix.PLANS` / `choose_plan` pick how a song is built ("own drop" when
  `find_chants` hears a wordless crowd, "straight in" for guitar-led songs, "riff" when the style's `Flow.riff` asks for it, else "sing-along"); `_dance_round`
  lays it out. The chorus is always sung whole and in order, never one line round and round (the old form played its first four bars twice, then went round up to five times).
- Before a drop everything is as full as the singer: the song's own band *and bass* stay (`role_of`, `g_bass`), `MUSIC_UNDER` and `LOW_UNDER` hold them against the
  voice four bars at a time, a synth bass (`floor`) only makes up what is missing, and all of it leaves in the last two bars.
- `RIFFS`: a drop's stab plays a whole bar with two or more hits between the beats, in festival styles five or six hits in all; the song picks among its style's four (`pick_rhythm(number=)`). In festival styles the
  bass moves with it (`Party.joined`): with an off-beat bass of its own, that off-beat was all one could make out. Nobody singing: louder, brighter (`FLOOR_ALONE`, `BITE`), with a top line (`MOTIFS`).
- Tuning of a drop: measure it (chroma of the voice against everything else over 180 Hz, semitone clashes, beside the same bars of the original). The user heard
  Clarity's chant as "not in tune with the drop at all": 0.40 against 0.16 on the record. Two causes. We put chords of our own under a chant written for others: in an
  "own drop" the song's chords and bass now play (`chanted`), louder, under our beat. And distorting the bass (`growl`) makes a major third, wrong under every minor
  chord and 10 dB over the riff: `partybass` and `snarl` have octaves and fifths only.
- **A drop must share its chords, its band and its timing with the song.** The user heard two drops as "not aligned with the song" and "instruments just thrown in",
  and liked every moment where the song's own band plays. Four causes, all measured. (1) `Chord.then`: many songs change chord twice a bar (We Got History A minor/G,
  F/C, which VAVO plays all through its drop); we knew one a bar, so riff and bass were wrong half the time. Use `chord.at(part)`, never the root alone.
  (2) An "own drop" is the bars that *follow the chorus*, as recorded: voice, synths and bass of `Form.own` stay one block (`crowd`, `OWN_DROP`) with our beat under it.
  A later chant had another line over it and came in halfway through its phrase. (3) The band in the drop is levelled against the stab and chopped to its rhythm
  (`Party.band`, `chop`, `_chopped`); as a share of its old level it lay 20 dB under. (4) Stretching a song by a quarter hands it back 10 ms late: `warp_stems` measures again.
- **Chords change where the song changes them, to the eighth** (`analysis._push`): `Chord.cut` is where in the bar `then` takes over, `Chord.early` says that a chord starts an eighth before its bar.
  Ask `chord.at(part)` or `chord.changes()`, never "the second half". `look_ahead` comes last, when the bars are in playing order. We Got History is on G from the fourth eighth; we waited for the fifth.
- **A drop is one loop of the song, held** (`hold_loop`): singer in the song's order, band and riff on the loop's two or four bars. Not for a song's own drop, nor where it rubs against the singing.
  The bass is held from hit to hit (`Layer.length` 0) and only ducks; the riff says the same thing three times and answers in the fourth bar (`turned`); bar 8 runs on up to its last beat.
  The riff's top note agrees with the sung one (`top_line`), under the singer too, and is another tune from the ninth bar on. All from 101 measured drops: playbook, section 7.
- Run `research/card.py` on the drops of every new render. `PARTY_TONE`, `PARTY_PATH`, `BITE`, `HIGHER` and `loud` in `PARTY` were set by it: change them with the card, not by feel.
- A drop's music does not stop between hits: `Party.bed` holds the stab's chord under it. Seven professional sources: music falls 8 to 19 dB between hits, the kick has 7 to 12 dB
  less at 150 Hz to 1 kHz than at its bottom, bass 2 to 10 dB under the kick. New chords (`drop_chords`) only where the song's own rub clearly worse against the voice.
- `own_loop` only repairs the odd misheard chord (80% of bars must agree): at 60% it put the second half of We Got History's chorus under its first half.
- Country drops are led by saws with the song's own guitars behind (`Party.band`): a made-up slide guitar was heard as "electric piano or something".
- A pick-up of half a bar belongs before the drop (`find_choruses`, `late`): We Got History's drop came a bar early.
- Lyrics are read without the speech filter (`words.listen`); `really_sung` drops words made up in silence. The cache is `.words2.json`.
- A dance style is a `remix.Drop` (chord sound, its rhythms, who plays the tune and when, note length, balance)
  plus a `remix.Flow` (bars of riff, drop lengths, build, whether the beat runs under the verse) plus a tempo of
  its own (`bpm_range` narrower than 8% means "always this speed"). Who plays outside the drop: `arrange_club`,
  `arrange_tropical`, `arrange_folk`; `Genre.form` picks.
- Outside the drop a club style is a `remix.Scene`: who plays under the verse, the lift and the build, and how much of the
  song's own band stays (`band`). With 70% of the band left in, every style's verse was the same recording again.
  `effects.club_width` keeps drops as narrow as the pros' (sides -4 dB or less, 0.3-5 kHz): ours had crept to 0.
- A drop has its own chords (`remix.drop_chords`): a loop the style likes (`Drop.loops`), used only where it rubs no worse
  against the sung notes than the song's own (`_rub`), the same in every drop of a song. EDM, progressive, country and
  tropical keep the song's chords, as Gervais did with Young and Beautiful (IV V vi I, 116 -> 126 BPM). Measured in 65
  drops of two DJ sets: a new chord every 3 bars in the drop against 1.8 before it, and 70% of bars repeat the one four before.
- Who plays a drop is in `casts.py`: a lead for eight bars, another for the next eight, then both; somebody who answers
  where the tune leaves room (`Drop.says`, `room_for_answer`), percussion and fills. Bars 5-8 of every eight are a twist on
  bars 1-4, never a copy. Measured on 65 drops: a bar is 0.41 alike to the one four later; one lead over one chord sound was 0.8+.
- The drop lands after the hook's last line, where the song steps back (`find_choruses`: `sings_on`, `softens`, `ends_badly`). A word on the
  last beat is the next bar's pick-up (`words.hook`): counted in its own bar it moved Hot N Cold's drop onto "you're up".
- A drop is beat, bass, one set of chords, one lead (`crowd_drop`, `play_hook`, `BEAT_FIRST`); something joins after eight bars, more in the last.
  The user found the stacked version "too many instruments and not enough of the beat". Measure balance from the mixer's own buses:
  a separator files a synth bass under "other".
- If tests or renders crash with a segmentation fault inside numba, its cache is damaged: set `NUMBA_CACHE_DIR` to an empty folder.
- **The drop of every dance style but tropical is a `remix.Party`: kick, clap, one bass, one short stab, the singer.** The user heard riff drops with chords,
  lead and answers as "random instruments just playing", then "too much instruments and not enough beat", and picked the version where the
  chorus is sung from the first beat. `party()` clears the drop bars and puts the four parts in; the synth lead only plays in a drop nobody
  sings in. The song's line-up (`Palette.cast`) chooses the stab and the percussion that joins; `Palette.front` replaces the stab.
- What made those drops tame was our own finishing: `match_tone` pulled every one to the middle of two DJ sets and took the bass back out (now
  `PARTY_TONE`), and `_flow` filled the step back before each new eight bars. When a change in the mix does not show, look at what runs after it.
- Check a drop on small speakers too: over 250 Hz it was 2.7 dB under the build before it. The bass has a growl for that, the build a lower `PARTY_PATH`.
  Voice against the whole drop, separated: -12 dB (FERDYN -13, Clarity -12, Gervais -12); ours was -7.
- The gap after a hit is what people move to: drop stabs are dry (hardly any reverb), and everything pumps at 0.85 or more. The first hit of a
  drop opens wider than the rest, but gently: a crash at +1 dB there made the limiter take 4 dB of bass out of that very beat.
- The singer hides differences between styles: compare drops with the voice separated out (EDM/house 7 with it, 20 without).
- Instruments must belong: `casts.pick` scores line-ups on what the recognizer hears, how held the tune is and how bright the band;
  `casts.tailor` lets in at most one family the song or style does not have (others get a synth, `STAND_IN`), `_introduce` plays it
  softly before the drop, and riff, answers and percussion take the pattern closest to the song's own groove (`groove_of`, `leans`).
- Loudness: `_flow` holds every bar to `PATH`. The user found drops 10-11 dB over the verses, a 14 dB leap at her pick-up and a hole
  after the drop hard to listen to; finished remixes have their typical moment 2-3 dB under the top (Gervais 5). Do not widen it again.
- Key: `natural_key` moves singer and band a semitone or two with a new speed (app and CLI; off with `--keep-key` or a key shift).
- The busier the drop, the more it covers the voice: `_clear_the_words` measures every sung bar and moves the instruments
  aside at 1-4 kHz. Check a new line-up by separating the render again and comparing the voice with the band.
- Acoustic instruments are recordings (`sampler.py`); generated imitations of brass, guitar, banjo and sax scored near 0 with
  the app's own recognizer. A new one: add it to `packaging/make_samples.py`, which also measures its tuning. Only free licences.
- Tropical, measured on Kygo's remix of Often next to the original: singer sped up 67 -> 80 BPM and not transposed; nothing below
  110 Hz in the bars before a drop (30 dB down); the drop 6-8 dB over them; first drop at 1:00; the last drops carry the whole
  chorus with the riff going on beneath it (voice 2 dB over the band at 1-4 kHz). Hence `Genre.slow_range`, `make_form(slow=)`,
  `BAND_OVER`. FERDYN's Hot N Cold: tempo kept (132), up a semitone, the song's own four chords started from another one,
  two 16-bar drops, 4-5 dB up.
- A drop grows (upper middle +1 dB after 8 bars, +2 dB after 12 in those sets) and the last one is no copy of the first:
  `Drop.last` is a part only it has, and the tune is doubled an octave up.
- Speed: 86% of tempo changes in 1,557 real DJ mixes are under 5% (Kim et al. 2020); Sound On Sound calls 10% safe and 30%
  a chipmunk. Past 25% the app says so and names styles nearer the song's speed.
- The song's own instrument only colours a drop (`remix.COLOUR`, -8 dB). When it led, all styles of one song were
  the same organ and the listener noticed at once. It leads only when chosen by hand (`Palette.front`).
- To check that styles differ, render several on *one* song and compare the first drops pairwise (MFCC distance): below
  20 is the same drop twice. EDM, country EDM and progressive were at 12 to 15 while they shared the saws; now 31 to 41.
- A defined drop has gaps: level per 16th, 300-5000 Hz, should move 3 dB or more within a bar (ours were at 2.1-2.3).
- "Clarity" (Zedd), measured: the synth chords are the loudest part (0.5-2 kHz at -8 against the total), about 10 dB
  down on each kick and back up by the last half of the beat; 16 bars of riff, then 8 bars of the sung chorus
  over the same beat, louder still; bass gone and snares rising for the last bars before; ends ringing.
- A drop is one idea, not a pile of parts: one rhythm, the song's own tune, kick on top
  (`remix.crowd_drop`, `anthem_line`). A hit remix measured, relative to the drop's total level:
  30-120 Hz -3, 120-1000 Hz about -8, 4-14 kHz -7 to -10 dB, bass ducked about 15 dB on each kick.
- The song's instruments come from `palette.listen` (CED-tiny on the "other" stem). Checked on 60 tagged ccMixter
  tracks: scores above 0.08 are nearly always right, quiet or busy tracks score near zero and fall back to the
  style's sounds. To see if a swap is audible, compare the drop before and after *for the same song* (MFCC
  distance: synth for synth is 7-10, a real change 20+). Two songs' drops differ by about 27 whatever plays.
- The beat detector changes its count inside fast songs (200 here, 100 there) and can follow a cross-rhythm.
  Unfixed, whole passages play at double speed on the steady grid. `_fill_beats` and `_bridge` repair it; check
  that no gap in `Analysis.beats` strays more than 15% from the median. Bass hits on the beat are good evidence.
- Loudness and tone of a drop: `effects.club_master`, aimed at 65 drops from two DJ sets (medians of the drop's total:
  30-60 Hz -6, 60-120 -7, 120-250 -11, 250-500 -11, 0.5-1k -10, 1-2k -12, 2-4k -14, 4-8k -16, 8k+ -19 dB; step into
  the drop 2.3 dB, range 1-4.2; peak to average 8.9). Whatever the limiter takes from the drops, the rest gives up too.
- The user can say where the chorus starts (`TransformOptions.chorus`, the box under the song, `--chorus`). That always wins.
- A singer in the middle must stay there: measure sides against middle before and after any stretch or pitch step
  (-26 dB in, -26 dB out). Rubber Band through ffmpeg needs `channels=together`; without it the voice went to -0.2.
- The club tone (`match_tone`) comes before the user's effects and EQ. After them it cancels "More bass".
- `_render_voice` and `match_gain` are cached: clear them when comparing two versions of an instrument in one process.
- Chorus finding: write down the true starts from the lyrics *before* running it, on songs never used for tuning, and
  use at least seven. Four songs once said 7 of 8 where seven said 9 of 14, worse than what was there.
- One song is not a test. "Young and Beautiful" has a chorus far louder than its verse, which hid that chorus
  detection failed on bands. Check arrangement changes on several styles; ccMixter has openly licensed songs
  with singing (keep them out of the repo). Six were used: country without a repeated word, pop, 165 BPM rock
  with no gaps in the voice, a 70 BPM ballad, soul, indie. Lyrics from a speech model show the true choruses.
- `cut_points` decides where the singer starts and stops at every join; "chopped" in its result should be False.
- Two DJ sets (74 drops found, 13 taken apart; medians): bass gone for the 6-8 bars before, back 13-15 dB
  up; drop about 16 bars; riff alone for 7 bars, drums cut in bar 8, voice over the full drop in bars 9-16
  (10 of 13) with new words, not the build's; the riff's bars are 0.9 alike. Relative to the drop: drums
  -5, synth 120-600 Hz -13 to -16, voice -5 to -8; build drums -13. Check new drops against these.
- The singer goes through the same time map as everything else. Never stretch one without the other.
  On top of that `timing.tighten` nudges her words (at most 0.1 s) onto the beat.

## Rules

- Never commit songs, stems or renders. Never put a key in code, logs or tests.
- The voice changer alters the singer's own voice. It must not imitate other real singers.
- All requests to Claude go through `djai/claude.py`. Forms there may have at most 24 optional
  fields and 16 "or null" fields on this model; `Form` makes every field required.
- Memory matters: people run this on 16 GB. A full remix peaks near 5 GB. Keep the ONNX memory
  arena off (`models.session`) and render one remix at a time (`web.py`).
- Page controls that follow the style (`data-optional`) send nothing until touched. An unticked box once switched the build-ups
  off for every style that has them. Settings saved by the page carry `v: 2`.
- "Faster" sends the remix's `beat` with the new BPM, or the count can flip and the singer runs at double speed.
- Things a remix cannot do without (AI token, enough song) are checked before the long work and raised as `progress.Mistake`.
- In `desktop.Api` anything the page must not reach starts with an underscore.
- Windows: window icons must be `.ico`; the app has no console, so problems go to
  `%APPDATA%\AI DJ\ai-dj.log`.
