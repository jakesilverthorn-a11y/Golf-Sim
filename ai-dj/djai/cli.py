"""Command line: `djai transform song.mp3 --genre country -o song_country.mp3`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import genres as genre_lib
from .instruments import VOICES, Layer, default_layer
from .palette import FAMILIES
from .progress import times


def parse_layer(spec: str) -> Layer:
    """'banjo', 'kick:X...X...X...X...', or 'bass:x.x.x.x.x.x.x.x.:R8' (sound[:pattern[:notes[:octave]]])."""
    parts = spec.split(":")
    sound = parts[0].strip().lower()
    if sound not in VOICES:
        raise SystemExit(f"unknown instrument '{sound}'. Choose from: {', '.join(sorted(VOICES))}")
    get = lambda i: parts[i] if len(parts) > i and parts[i] else None  # noqa: E731
    try:
        return default_layer(sound, pattern=get(1), notes=get(2), octave=int(get(3)) if get(3) else None)
    except ValueError as e:
        raise SystemExit(str(e))


def _pairs(items: list[str], what: str) -> dict[str, float]:
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        try:
            out[k.strip().lower()] = float(v)
        except ValueError:
            raise SystemExit(f"--{what} expects name=number, got '{item}'")
    return out


def _resolve_genre(args):
    if args.preset:
        with open(args.preset) as f:
            return genre_lib.Genre.from_dict(json.load(f))
    if args.style:
        from .stylist import design_genre

        print(f"asking Claude to design a '{args.style}' style...", file=sys.stderr)
        g = design_genre(args.style)
        print(f"  -> {g.name}: {g.description}", file=sys.stderr)
        return g
    if args.genre:
        return genre_lib.get(args.genre)
    return None


def cmd_transform(args) -> None:
    from .audio import load, save
    from .pipeline import TransformOptions, transform

    genre = _resolve_genre(args)
    if genre and args.save_preset:
        with open(args.save_preset, "w") as f:
            json.dump(genre.to_dict(), f, indent=2)
        print(f"saved preset to {args.save_preset}", file=sys.stderr)

    out = args.output
    if not out:
        stem, _ = os.path.splitext(args.song)
        tag = genre.name if genre else (args.mode if args.mode != "none" else "remix")
        out = f"{stem}_{tag}.wav"

    t0 = time.time()
    y = load(args.song)
    voice = None
    if any(v not in (None, False) for v in (args.voice, args.voice_pitch, args.formant, args.autotune, args.harmony,
                                            args.vocals, args.voice_reverb, args.voice_echo, args.voice_colour)) or args.double:
        from .voice import VoiceOptions

        voice = VoiceOptions(
            preset=args.voice or "natural", level=1.0 if args.vocals is None else args.vocals,
            pitch=args.voice_pitch, formant=args.formant, autotune=args.autotune or 0.0,
            harmony=args.harmony or "none", harmony_level=args.harmony_level, double=args.double,
            reverb=args.voice_reverb or 0.0, echo=args.voice_echo or 0.0, colour=args.voice_colour or "none",
        )
    mashup = load(args.mashup) if args.mashup else None
    eq = tuple(float(v) for v in args.eq.split(",")) if args.eq else (0.0, 0.0, 0.0)
    if len(eq) != 3:
        raise SystemExit("--eq expects low,mid,high in dB, e.g. 3,0,-2")
    opts = TransformOptions(
        genre=genre, mode=args.mode, bpm=args.bpm, tempo=args.tempo, semitones=args.pitch, auto_key=not args.keep_key and not args.pitch, varispeed=args.varispeed,
        drums_from=args.drums_from, instruments_from=args.instruments_from, intensity=args.intensity, closeness=args.closeness, timing=args.timing, drop_sound=args.drop_sound, take=args.take, chorus=times(args.chorus),
        swing=args.swing, builds=args.builds, voice=voice, stems=_pairs(args.stem, "stem"), separation=args.separation,
        add=[parse_layer(s) for s in args.add], remove_drums=args.no_drums,
        mashup=mashup, mashup_part=args.mashup_part, mashup_level=args.mashup_level,
        effects=[e.strip() for e in args.fx.split(",") if e.strip()] if args.fx else [],
        eq=eq, low_cut=args.low_cut, high_cut=args.high_cut, width=args.width, loudness=args.loudness,
        fade_in=args.fade_in, fade_out=args.fade_out, intro_bars=args.intro_bars, outro_bars=args.outro_bars,
        stutter=args.stutter, tape_stop=args.tape_stop, reverse=args.reverse,
        ai_backend=args.ai, ai_mix=args.ai_mix, ai_prompt=args.ai_prompt, start=args.start, end=args.end,
    )
    opts.title = os.path.basename(args.song)
    result = transform(y, opts=opts, progress=lambda m: print(f"  {m}", file=sys.stderr))
    save(out, result.audio, result.sr)
    print(json.dumps(result.summary(), indent=2))
    print(f"wrote {out} in {time.time() - t0:.1f}s", file=sys.stderr)


def cmd_analyze(args) -> None:
    from .analysis import analyze
    from .audio import SR, load

    print(json.dumps(analyze(load(args.song), SR).summary(), indent=2))


def cmd_genres(args) -> None:
    from .instruments import CATEGORIES
    from .pipeline import EFFECTS, MODES
    from .voice import COLOURS, HARMONIES, PRESETS

    for cat, items in genre_lib.by_category().items():
        print(f"\n== {cat}")
        for g in items:
            lo, hi = g.bpm_range
            print(f"  {g.name:13s} {lo:3.0f}-{hi:3.0f} BPM  {g.description}")
    print("\n== Remix types (--mode)")
    for name, m in MODES.items():
        print(f"  {name:16s} {m.description}")
    print("\n== Voices (--voice)")
    print("  " + ", ".join(PRESETS))
    print(f"  harmonies: {', '.join(HARMONIES)}; colours: {', '.join(COLOURS)}")
    print("\n== Instruments (--add)")
    for cat, items in CATEGORIES.items():
        print(f"  {cat}: {', '.join(items)}")
    print("\n== Effects (--fx name or name=amount 0..1)")
    print("  " + ", ".join(EFFECTS))


def cmd_serve(args) -> None:
    from .web import create_app

    app = create_app()
    print(f"AI DJ running at http://{args.host}:{args.port}", file=sys.stderr)
    app.run(host=args.host, port=args.port, threaded=True)


def cmd_app(args) -> None:
    from .desktop import main as desktop_main

    sys.exit(desktop_main([]))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="djai", description="AI DJ: change a song's genre, tempo, key and instruments.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transform", help="re-style a song")
    t.add_argument("song")
    t.add_argument("-o", "--output", help="output file (.wav, .mp3, .flac); default <song>_<genre>.wav")
    style = t.add_mutually_exclusive_group()
    style.add_argument("-g", "--genre", help=f"built-in genre: {', '.join(genre_lib.GENRES)}")
    style.add_argument("-s", "--style", help='describe any style in words; Claude designs it (e.g. "sea shanty")')
    style.add_argument("--preset", help="genre preset JSON file (see --save-preset)")
    t.add_argument("--save-preset", help="write the genre used to a JSON file you can tweak and reuse")
    speed = t.add_mutually_exclusive_group()
    speed.add_argument("--bpm", type=float, help="exact target tempo")
    speed.add_argument("--tempo", type=float, help="tempo multiplier: 1.2 = 20%% faster, 0.8 = slower")
    t.add_argument("--pitch", type=float, default=0.0, help="change key by N semitones (+/-)")
    t.add_argument("--keep-key", action="store_true", help="stay in the song's own key; otherwise a new speed moves singer and band up or down a little")
    t.add_argument("--add", action="append", default=[], metavar="INSTRUMENT[:PATTERN[:NOTES]]",
                   help="layer in an instrument, e.g. --add banjo --add kick:X...X...X...X...")
    t.add_argument("--no-drums", action="store_true", help="strip the song's own drums")
    from .pipeline import MODES
    from .voice import COLOURS, HARMONIES, PRESETS

    r = t.add_argument_group("remix type")
    r.add_argument("-m", "--mode", default="none", choices=list(MODES), help="slowed_reverb, nightcore, instrumental, 8d ...")
    r.add_argument("--varispeed", type=float, default=0.0, help="speed AND pitch together in semitones, like a turntable")
    r.add_argument("--drums-from", help="genre mash-up: take the drums from this genre (e.g. -g country --drums-from trap)")
    r.add_argument("--instruments-from", help="genre mash-up: take the instruments from this genre")
    r.add_argument("--chorus", default="", help="where the choruses start in the song, such as 0:45,1:46 (default: found automatically)")
    r.add_argument("--closeness", type=float, default=0.75, help="how near the singer sounds, 0..1: removes the recording's own echo (default 0.75)")
    r.add_argument("--drop-sound", default="match", choices=("match", "style", *FAMILIES),
                   help="instruments for the drop: match = the ones heard in the song (default), style = the style's own, or pick a family")
    r.add_argument("--timing", type=float, default=0.85, help="how firmly the singer's words are pulled onto the new beat, 0..1 (default 0.85, 0 = as sung)")
    r.add_argument("--intensity", type=float, default=1.0, help="how strongly to apply the genre: 0..1.5 (default 1)")
    r.add_argument("--swing", type=float, help="override swing, 0..0.5")
    r.add_argument("--take", type=int, default=0, metavar="N", help="other instruments in the drop: 1, 2, ... for the style's other line-ups (default 0 = the one that suits the song)")
    r.add_argument("--builds", action=argparse.BooleanOptionalAction, default=None, help="snare rolls + risers before drops")
    r.add_argument("--intro-bars", type=int, default=0, help="add a DJ drum intro of N bars")
    r.add_argument("--outro-bars", type=int, default=0, help="add a DJ drum outro of N bars")
    r.add_argument("--stutter", type=int, default=0, metavar="N", help="beat-repeat glitch every N bars")
    r.add_argument("--tape-stop", action="store_true", help="end with a turntable power-down")
    r.add_argument("--reverse", action="store_true", help="play it backwards")

    v = t.add_argument_group("voice")
    v.add_argument("--voice", choices=list(PRESETS), help="voice changer preset")
    v.add_argument("--voice-pitch", type=float, help="shift the singer's pitch by N semitones")
    v.add_argument("--formant", type=float, help="shift the voice's character (formants): - deeper/bigger, + smaller/brighter")
    v.add_argument("--autotune", type=float, help="0..1 pitch correction to the song's key (1 = hard robotic)")
    v.add_argument("--harmony", choices=list(HARMONIES), help="add harmony voices")
    v.add_argument("--harmony-level", type=float, default=0.5)
    v.add_argument("--double", action="store_true", help="double-track the vocal")
    v.add_argument("--voice-reverb", type=float, help="0..1")
    v.add_argument("--voice-echo", type=float, help="0..1")
    v.add_argument("--voice-colour", choices=list(COLOURS))
    v.add_argument("--vocals", type=float, help="vocal level: 0 = karaoke, 1 = as is, 1.5 = louder")

    st = t.add_argument_group("stems & mash-up")
    st.add_argument("--stem", action="append", default=[], metavar="NAME=GAIN",
                    help="level of the song's own vocals/drums/bass/other, e.g. --stem drums=0 --stem bass=1.5")
    st.add_argument("--separation", default="auto", choices=["auto", "neural", "fast", "demucs"],
                    help="stem splitter: neural (default; downloads its models once), fast (offline, rough) or demucs (pip install demucs)")
    st.add_argument("--mashup", metavar="SONG", help="mash up with a second song (matched to tempo and key)")
    st.add_argument("--mashup-part", default="vocals", choices=["vocals", "instrumental", "drums", "full"])
    st.add_argument("--mashup-level", type=float, default=1.0)

    mx = t.add_argument_group("effects & mix")
    mx.add_argument("--fx", help="comma-separated effects with optional amount 0..1: reverb=0.4,echo,phaser")
    mx.add_argument("--eq", help="low,mid,high in dB, e.g. 3,0,-2")
    mx.add_argument("--low-cut", type=float, default=0.0, help="Hz")
    mx.add_argument("--high-cut", type=float, default=0.0, help="Hz")
    mx.add_argument("--width", type=float, default=1.0, help="stereo width: 0 mono, 1 normal, 2 very wide")
    mx.add_argument("--loudness", type=float, default=-14.0, help="master loudness (RMS dB), e.g. -10 louder")
    mx.add_argument("--fade-in", type=float, default=0.01, help="seconds")
    mx.add_argument("--fade-out", type=float, default=0.5, help="seconds")
    t.add_argument("--ai", choices=["replicate", "local"], help="also run generative AI (MusicGen) re-styling")
    t.add_argument("--ai-mix", type=float, default=1.0, help="AI vs engine blend, 0..1 (default 1 = all AI)")
    t.add_argument("--ai-prompt", help="override the text prompt sent to MusicGen")
    t.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    t.add_argument("--end", type=float, help="end time in seconds")
    t.set_defaults(func=cmd_transform)

    a = sub.add_parser("analyze", help="show tempo, key and chords")
    a.add_argument("song")
    a.set_defaults(func=cmd_analyze)

    sub.add_parser("genres", help="list genres, instruments and effects").set_defaults(func=cmd_genres)

    s = sub.add_parser("serve", help="start the web DJ interface")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)
    s.set_defaults(func=cmd_serve)

    sub.add_parser("app", help="open the desktop app").set_defaults(func=cmd_app)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
