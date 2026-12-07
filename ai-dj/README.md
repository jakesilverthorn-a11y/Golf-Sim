# AI DJ

Take any song and change it: make it **country**, **EDM**, **lo-fi**, **trap** and more,
speed it up or slow it down, change its key, and layer in new instruments that follow the
song's beat and chords.

## How it works

1. **Listen.** The song is analysed for tempo, beat grid, bar lines, key and the chord of
   every bar.
2. **Re-time.** Each genre has a natural tempo range (EDM 124-130, country 88-118...). The
   song is time-stretched into that range without changing its pitch. A 64 BPM ballad is
   treated as 128 "double time" instead of being sped up 2x.
3. **Make room.** The song's own drums are separated out and turned down, and its low end
   is cleared for the new bass.
4. **Play along.** New parts (drums, bass, banjo, supersaws, organ skanks, 808s...) are
   synthesised and sequenced on the song's beat grid, playing the song's own chords.
5. **Colour.** Genre effects: sidechain pumping for EDM, vinyl crackle for lo-fi, slap-back
   room for country, dub echo for reggae, then mastering.

Three kinds of AI are involved:

| Feature | What it does | Needs |
|---|---|---|
| Music analysis | beat, key and chord detection | nothing (runs locally) |
| `--style "..."` | Claude designs a new genre preset from your description ("sea shanty", "bossa nova") | Anthropic API key |
| `--ai replicate` / `--ai local` | Meta's MusicGen-Melody writes brand-new music in the style, following the song's melody | Replicate token, or torch + a GPU |

Without any keys, the 10 built-in genres plus every tempo, key, instrument and effect
control work offline.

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

Drop in a song, pick a genre (or type a style), set speed and key, toggle instruments and
effects, and press Transform. Results stack up so you can compare and download them.

### Command line

```bash
djai genres                                        # list genres, instruments, effects
djai analyze song.mp3                              # tempo, key, chords

djai transform song.mp3 -g country                 # -> song_country.wav
djai transform song.mp3 -g edm -o song_edm.mp3
djai transform song.mp3 --tempo 1.15               # 15% faster, same pitch
djai transform song.mp3 --bpm 128 --pitch -2       # exact tempo, down a whole step
djai transform song.mp3 --add banjo --add tambourine
djai transform song.mp3 --add "kick:X...X...X...X..." --add "bass:x.x.x.x.x.x.x.x.:R8"
djai transform song.mp3 --fx nightcore
djai transform song.mp3 -g lofi --fx reverb,echo --start 30 --end 90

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
- MusicGen writes up to ~30 s at a time; longer songs are generated in bar-aligned chunks
  and crossfaded, so there can be small changes in feel at chunk boundaries. It does not
  sing lyrics.
- Detection assumes 4/4 time.
- Only transform music you have the rights to use.

## Code map

| File | Role |
|---|---|
| `djai/analysis.py` | tempo, beats, downbeats, key, per-bar chords |
| `djai/effects.py` | time-stretch/pitch (Rubber Band), drum separation, EQ, reverb, delay, sidechain, lo-fi, mastering |
| `djai/instruments.py` | synthesised instruments and the beat-locked step sequencer |
| `djai/genres.py` | the 10 genre presets |
| `djai/pipeline.py` | ties it together |
| `djai/stylist.py` | Claude designs presets from text |
| `djai/ai.py` | MusicGen-Melody via Replicate or locally |
| `djai/web.py`, `djai/static/index.html` | the interface (browser and desktop) |
| `djai/desktop.py` | desktop window, native open/save dialogs |
| `djai/settings.py` | API keys and output folder, stored per user |
| `packaging/` | icon and PyInstaller recipe for the desktop builds |
| `djai/cli.py` | `djai` command |

Run the tests with `pytest` (no network or keys needed; a test song is synthesised).
