# AI DJ

Take any song and change it: make it one of **46 genres** (or mash two together, like
country instruments over trap drums), pick a **remix type** (slowed + reverb, nightcore,
vaporwave, 8D, karaoke, extended DJ mix...), **change the singer's voice**, speed it up or
slow it down, change its key, rebalance the song's own vocals/drums/bass, mash it up with a
second song, and layer in new instruments that follow the song's beat and chords.

## What you can change

| | Options |
|---|---|
| **Genre** (46) | Electronic: EDM, country EDM, house, progressive house (Avicii style), tropical house (Kygo style), synthwave, techno, tech house, trance, dubstep, drum & bass, future bass, UK garage, hardstyle, Jersey club, chiptune. Hip-hop & R&B: boom bap, trap, phonk, drill, R&B. Latin & global: reggae, reggaeton, moombahton, afrobeats, amapiano, dancehall, bossa nova, salsa, Celtic. Band & acoustic: country, rock, disco, bluegrass, metal, punk, funk, soul, gospel, blues, jazz, unplugged, piano ballad, orchestral. Chill: lo-fi, ambient. Or describe any style and Claude designs it. |
| **Genre mash-up** | drums from one genre, instruments from another; genre intensity 0-150%; swing; build-ups before drops |
| **Remix type** (18) | slowed, slowed + reverb, sped up, nightcore, vaporwave, chopped & screwed, 8D audio, instrumental/karaoke, a cappella, drumless, no bass, extended DJ mix, glitch/stutter, tape-stop ending, reversed, old radio, underwater |
| **Voice** (21 presets) | deeper, higher, masculine, feminine, child, chipmunk, giant, demon, robot, hard auto-tune, pop polish, alien, vocoder, whisper, choir, angelic, telephone, old radio, megaphone, stadium. Plus separate controls for pitch, character (formants), auto-tune amount, harmonies (third, fifth, octaves, choir), double-tracking, voice reverb/echo, tone colour, vocal level |
| **The song's own parts** | levels for vocals, drums, bass and everything else (neural splitter) |
| **Mash-up** | add a second song's vocals, instrumental, drums or the whole thing, auto-matched to tempo, key and downbeat |
| **Instruments** (54) | drums & percussion, 808s, basses (reese, wobble, log drum...), guitars, banjo, sitar, fiddle, strings, keys, accordion, synths, chiptune, choir, brass, flute, marimba, vibes, steel pan, bells, risers and impacts. In the app every part is a step grid you can edit |
| **Effects** (23, each with an amount) | reverb, echo, chorus, flanger, phaser, tremolo, trance gate, auto-pan, 8D, lo-fi, telephone, underwater, bass boost, bright, warm, distortion, bitcrusher, stereo wide, mono, sidechain pump, filter sweep, stutter, tape stop |
| **Mix & output** | 3-band EQ, low/high cut, stereo width, loudness, fades, DJ intro/outro bars, start/end, MP3/WAV/FLAC |
| **AI** | the AI producer turns "sad slowed country version with a deep voice" into all of the above; Claude designs new genres; MusicGen re-performs the song |

The app shows how far a remix is and how long is left, and you can cancel it. Finished remixes stay in
the app after you close it (the last 30). **Play the drop** jumps to the best part, and buttons such as
**More bass** or **Faster** change one thing about a remix in about half the time of the first.

In the app you can also save your own presets, hit **Surprise me** for a random
combination, and click **Use these settings** on any result to go back to it.

## How it works

1. **Listen.** A neural network finds the beats and bar lines; the key and the chord of every
   bar are read from the instruments, without the singing in the way.
2. **Split.** Neural networks separate the song into vocals, drums, bass and everything else,
   and take the recorded room echo off the voice so the singer is close, not at the far end of a
   hall (*Closeness* in the app, `--closeness`). Her words are nudged onto the new beat, each by a
   tenth of a second at most (*Timing*, `--timing`).
3. **Re-time.** Each genre has a natural tempo range (EDM 124-130, country 88-118...). Every
   part of the song, *the singer included*, goes through one beat-accurate time map onto a
   perfectly steady grid at the new tempo, so nothing drifts apart. Pitch stays put.
4. **Rebuild.** The song's own structure (intro, verses, choruses, breakdowns) decides what
   plays when: new parts enter on phrase lines, build into the choruses and thin out in quiet
   sections. New drums and bass *replace* the originals; the song's other instruments sit
   underneath as colour. Levels are set around the vocal. An extended DJ mix gets an intro and
   outro made from the song's own music, with the beat carrying straight into the first verse.
   Electronic genres get the form that successful club remixes of slow songs use, with proportions
   measured from one: verses with no drums at all, a chorus lifted by claps and bass but no kick,
   a build, a beat of near silence, then a drop about 10 dB louder than the verse, whose lead
   plays the singer's own chorus melody and brings the sung line back halfway. Twice, then out;
   bridges and extra choruses are left out. The voice is brightened to a finished-record tone.
   The song decides how it is put together: one with a wordless chant keeps it as its drop, a country song runs straight into its chorus,
   others build up with the whole chorus and sing it again over the beat. The verse stays as full as the singer.
   A dance drop is a hard kick and clap, one bass, one riff and the singer. Every style has its own
   of each, and its own running order and speed: organ bass and piano for house, a bouncing bass and
   almost nothing else for tech house, banjo and a stomp for country EDM, glittering sixteenths for trance. The verse, lift and build are played by the style's instruments too, and the drop keeps the song's own chords and lets its own band play the riff along with the synths. Another network listens for the instruments in the recording, and
   those play along quietly behind the style's own, with a second one joining for the last drop.
   Which of a style's rhythms is used comes from how the chorus is sung, and recordings that are slightly sharp or flat are moved into tune
   with the new parts. *Drop sound* in the app (`--drop-sound`) puts an instrument of your choice in front. Every dance style
   has three line-ups for its drop; the song's own instruments, tune and groove decide and adapt them, and *Drop line-up* (`--take 1`, `--take 2`) or
   *Other drop instruments* under a finished remix gives you another.
   Tropical house has its own form, taken from published breakdowns of Kygo's songs: slowed to about
   103 BPM, piano and strings under the voice, chords and bass bouncing together on every third
   sixteenth (only in the drop), pan flutes in octaves that glide and slide down at the end of the
   phrase, percussion arriving piece by piece, and a second verse that keeps a light beat. A song too
   fast for 103 but slow at heart goes to 80 BPM instead, so the singer is moved on, not dragged.
   Progressive house follows published recreations of Avicii's songs: strummed guitar under the
   voice, then piano and saws. The big drops
   are modelled on 13 drops measured in two DJ sets: a riff made from the song's own chorus
   tune for eight or sixteen bars, the last one a bar where drums and bass stop and she leads in, then the chorus sung
   over the full drop. The build has rolling drums and no bass, and the second drop is longer.
   The chorus is found by what comes back (words, tune, chords), and the singer only ever starts and
   stops between lines, or between words when a line is too long.
   It guesses wrong on some songs. Every remix says which chorus it used, and *Chorus starts at* under the song
   (`--chorus 0:45,1:46`) puts it right.
5. **Re-voice.** The vocals can be pitch-shifted with or without their formants, auto-tuned
   to the song's key, harmonised in key, vocoded against the chords, and more.
6. **Colour.** Genre effects: sidechain pumping for EDM, vinyl crackle for lo-fi, slap-back
   room for country, dub echo for reggae, then your effects, mix settings and mastering.

Three kinds of AI are involved:

| Feature | What it does | Needs |
|---|---|---|
| Music analysis | beat, key and chord detection | nothing (runs locally) |
| AI producer (app) | Claude turns a plain-language request into every setting | Anthropic API key |
| `--style "..."` | Claude designs a new genre preset from your description ("sea shanty", "bossa nova") | Anthropic API key |
| `--ai replicate` / `--ai local` | Meta's MusicGen-Melody writes brand-new music in the style, following the song's melody | Replicate token, or torch + a GPU |

Without any keys, all built-in genres, remix types, voices, instruments and effects work
offline.

## Desktop app

AI DJ runs as a normal desktop program on Windows, macOS and Linux: open a song with the
file picker (or drag it onto the window), choose what to do, listen, and **Save** the
result wherever you like. API keys go in **Settings** and are saved on your computer.
Everything it needs, including ffmpeg, is inside the app.

**Get it:** every push builds the app on GitHub. Open the repository's **Actions** tab,
pick the latest *AI DJ desktop app* run, and download from **Artifacts**:

| System | File | How to run |
|---|---|---|
| Windows 10/11 | `AI-DJ-Windows` (.zip) | Unzip, open the `AI DJ` folder, double-click **AI DJ.exe**. If SmartScreen warns, choose *More info -> Run anyway*. |
| macOS 12+ (Apple Silicon) | `AI-DJ-macOS` (.dmg) | Open the .dmg and drag **AI DJ** to Applications. First launch: right-click -> *Open* (or *System Settings -> Privacy & Security -> Open Anyway*). |
| Linux (x86-64) | `AI-DJ-Linux` (.tar.gz) | Extract and run `AI DJ/AI DJ`. |

The warnings appear because the app isn't code-signed. Pushing a tag such as
`ai-dj-v0.2.0` also publishes all three files on a GitHub Release.

**Install or update on Windows:** paste this into PowerShell (it adds Python if needed, and shortcuts):

```powershell
irm https://raw.githubusercontent.com/jakesilverthorn-a11y/Golf-Sim/claude/ai-dj-song-transform-ggbjab/ai-dj/install.ps1 | iex
```

**Run it from source** instead: `pip install -e ".[desktop]"` then `ai-dj` (or `djai app`).
On Linux also `pip install "pywebview[qt]"`.

**Build it yourself:** `cd packaging && python make_icons.py && pyinstaller ai-dj.spec`
(builds for the system you run it on). Output goes to `packaging/dist/`.

## Install (command line and browser versions)

```bash
cd ai-dj
pip install -e .            # needs ffmpeg on the PATH for mp3 and the best time-stretching
pip install -e ".[local-ai]"  # optional: run MusicGen on your own GPU
```

## Use it

### Web DJ

```bash
djai serve        # then open http://127.0.0.1:5000
```

Drop in a song, then either tell the AI producer what you want or set things yourself:
genre, remix type, voice, the song's own parts, instrument parts, effects, mix. Press
Transform. Results stack up so you can compare and download them.

### Command line

```bash
djai genres                                        # list genres, instruments, effects
djai analyze song.mp3                              # tempo, key, chords

djai transform song.mp3 -g country                 # -> song_country.wav
djai transform song.mp3 -g edm -o song_edm.mp3
djai transform song.mp3 --tempo 1.15               # 15% faster, same pitch
djai transform song.mp3 --bpm 128 --pitch -2       # exact tempo, down a whole step
djai transform song.mp3 --genre house --keep-key    # otherwise the key moves a little with a new speed
djai transform song.mp3 --add banjo --add tambourine
djai transform song.mp3 --add "kick:X...X...X...X..." --add "bass:x.x.x.x.x.x.x.x.:R8"
djai transform song.mp3 -g lofi --fx reverb=0.4,echo --start 30 --end 90

# remix types, voices, mash-ups
djai transform song.mp3 --mode slowed_reverb
djai transform song.mp3 --mode nightcore --voice chipmunk
djai transform song.mp3 --mode instrumental                       # karaoke
djai transform song.mp3 -g country --drums-from trap              # country trap
djai transform song.mp3 -g edm --builds --intro-bars 16 --outro-bars 16
djai transform song.mp3 --voice deeper --autotune 0.6 --harmony third
djai transform song.mp3 --voice-pitch -4 --formant -2 --double --voice-reverb 0.3
djai transform song.mp3 --stem drums=0 --stem bass=1.4 --separation demucs
djai transform song.mp3 -g house --mashup other.mp3 --mashup-part vocals
djai transform song.mp3 --varispeed -3 --fx phaser=0.5,8d --eq 3,0,-2 --width 1.4

# AI style designer (Claude)
export ANTHROPIC_API_KEY=...   # or: ant auth login
djai transform song.mp3 --style "1960s surf rock" --save-preset surf.json
djai transform other.mp3 --preset surf.json          # reuse/tweak it, no API call

# Generative AI rendition (MusicGen)
export REPLICATE_API_TOKEN=...
djai transform song.mp3 -g country --ai replicate              # all AI
djai transform song.mp3 -g country --ai replicate --ai-mix 0.5 # blend with the engine's version
```

### Instrument patterns

`--add sound[:pattern[:notes]]`. A pattern has one character per 16th note, 16 per bar
(32 or 64 for multi-bar loops): `X` accent, `x` hit, `-` ghost, `.` rest. For tonal
instruments, `notes` cycles across the hits: `R` root, `3` third, `5` fifth, `7` seventh,
`8` octave, `C` full chord, `A` arpeggio. Everything follows the current bar's chord.

Genre presets are plain JSON (`--save-preset`), so you can edit patterns, levels and
effects and feed them back with `--preset`.

## Limits worth knowing

- The built-in genres re-style a song by re-arranging around it: vocals and melody stay,
  drums and groove change, new instruments are added. For a full re-performance (real
  fiddles and pedal steel), use the MusicGen pass.
- The voice changer transforms the singer's own voice (pitch, character, tuning,
  harmonies, effects). It does not imitate other real singers.
- The first song you process downloads about 280 MB of models (once). Splitting a 4-minute song
  then takes a few minutes on an ordinary computer. The last five songs' separated parts are kept
  (about 100 MB each, in the `stems` folder next to the app's settings; delete it any time), so
  trying more remixes of them is much quicker, even after closing the app.
- Offline before that download, or with "Quick but rough" (`--separation fast`), a simpler
  splitter is used that leaves vocal traces in the backing. Remixes sound clearly worse.
- Remix types that change speed and pitch together move in whole semitones so the new
  instruments stay in tune.
- MusicGen writes up to ~30 s at a time; longer songs are generated in bar-aligned chunks
  and crossfaded, so there can be small changes in feel at chunk boundaries. It does not
  sing lyrics.
- Detection assumes 4/4 time.
- Only transform music you have the rights to use.

## Code map

| File | Role |
|---|---|
| `djai/analysis.py` | tempo, beats, downbeats, key, chords (up to two a bar) |
| `djai/effects.py` | time-stretch/pitch/formants (Rubber Band), varispeed, EQ, reverb, delay, modulation and DJ effects, mastering |
| `djai/stems.py` | vocals / drums / bass / other separation (MDX-Net networks, simple fallback, or Demucs) |
| `djai/models.py`, `djai/beats.py` | model downloads; neural beat and bar-line tracking |
| `djai/warp.py` | moves a performance onto a steady beat grid |
| `djai/remix.py` | the remix engine: structure, arrangement, balance, DJ intro/outro |
| `djai/voice.py` | voice changer: pitch and formants, auto-tune, harmonies, vocoder, robot, whisper... |
| `djai/instruments.py` | 75 instruments (synths made on the spot, acoustic ones recorded) and the beat-locked step sequencer |
| `djai/sampler.py`, `djai/samples/` | plays the recorded instruments: single notes from the MuseScore General SoundFont (MIT, see `samples/LICENSE.txt`) |
| `djai/casts.py` | the line-ups each dance style's drop can have, and which one suits a song |
| `djai/genres.py` | the 46 genre presets and genre mash-ups |
| `djai/pipeline.py` | remix types, effects list, and the whole chain |
| `djai/claude.py` | how the app talks to Claude: time limits, form limits, plain errors |
| `djai/words.py` | writes down the lyrics and finds the hook, so the drop follows the real chorus |
| `djai/progress.py` | stages, time left and Cancel |
| `djai/library.py` | saved remixes, presets and last settings, stored per user |
| `djai/palette.py` | hears which instruments a song uses and chooses the drop's sounds and rhythm |
| `djai/timing.py` | finds sung syllables and nudges them onto the beat |
| `djai/producer.py` | AI producer: plain words to settings (Claude) |
| `djai/stylist.py` | Claude designs presets from text |
| `djai/ai.py` | MusicGen-Melody via Replicate or locally |
| `djai/web.py`, `djai/static/index.html` | the interface (browser and desktop) |
| `djai/desktop.py` | desktop window, native open/save dialogs |
| `djai/settings.py` | API keys and output folder, stored per user |
| `packaging/` | icon and PyInstaller recipe for the desktop builds |
| `djai/cli.py` | `djai` command |

## Credits

Vocal splitting: UVR-MDX-NET Voc FT (Ultimate Vocal Remover project). Drum and bass splitting:
KUIELab MDX-Net. Echo removal: Reverb HQ by FoxJoy. Beat tracking: [Beat This!](https://github.com/CPJKU/beat_this) (CPJKU), ONNX
export from beat_this_cpp. Lyrics: [Whisper](https://huggingface.co/Systran/faster-whisper-base) through faster-whisper (MIT). Instrument recognition: [CED-tiny](https://huggingface.co/mispeech/ced-tiny) (Apache 2.0). Time-stretching: Rubber Band, through Spotify's Pedalboard (GPLv3).
The models are downloaded from their publishers, not shipped with the app; check their terms, and
Pedalboard's licence, before distributing or selling a packaged build.

Plans and listener feedback: [ROADMAP.md](ROADMAP.md). Working notes: [CLAUDE.md](CLAUDE.md).

Run the tests with `pytest -n 4` (no network or keys needed; a test song is synthesised).
