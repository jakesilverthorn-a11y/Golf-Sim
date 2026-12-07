"""Command line: `djai transform song.mp3 --genre country -o song_country.mp3`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import genres as genre_lib
from .instruments import DRUMS, VOICES, Layer

# What `--add <instrument>` plays when no pattern is given.
DEFAULT_PARTS = {
    "kick": ("X...X...X...X...", "R", 2), "kick808": ("X.........X.....", "R", 1), "snare": ("....X.......X...", "R", 2),
    "clap": ("....X.......X...", "R", 2), "rim": ("....x.......x...", "R", 2), "hat": ("x.x.x.x.x.x.x.x.", "R", 2),
    "openhat": ("..x...x...x...x.", "R", 2), "shaker": ("xxxxxxxxxxxxxxxx", "R", 2), "tambourine": ("x.x.x.x.x.x.x.x.", "R", 2),
    "crash": ("X" + "." * 63, "R", 2), "bass": ("x.x.x.x.x.x.x.x.", "R", 1), "sub": ("x.......x.......", "R", 1),
    "upright": ("x.......x.......", "R5", 1), "pluck": ("x..x..x...x..x..", "A", 3), "banjo": ("x.xx.xx.x.xx.xx.", "A", 3),
    "strum": ("x...x.x.x...x.x.", "C", 3), "supersaw": ("x.....x.....x...", "C", 4), "pad": ("x...............", "C", 3),
    "piano": ("x.......x.......", "C", 3), "rhodes": ("x.......x.......", "C", 3), "organ": ("..x...x...x...x.", "C", 4),
    "power": ("x.x.x.x.x.x.x.x.", "R", 2), "lead": ("xxxxxxxxxxxxxxxx", "A", 4),
}
DEFAULT_LENGTH = {"pad": 16, "rhodes": 8, "piano": 8, "sub": 7, "upright": 6, "strum": 3}


def parse_layer(spec: str) -> Layer:
    """'banjo', 'kick:X...X...X...X...', or 'bass:x.x.x.x.x.x.x.x.:R8' (sound[:pattern[:notes]])."""
    parts = spec.split(":")
    sound = parts[0].strip().lower()
    if sound not in VOICES:
        raise SystemExit(f"unknown instrument '{sound}'. Choose from: {', '.join(sorted(VOICES))}")
    pattern, notes, octave = DEFAULT_PARTS[sound]
    if len(parts) > 1 and parts[1]:
        pattern = parts[1]
    if len(parts) > 2 and parts[2]:
        notes = parts[2]
    gain = -6.0 if sound in DRUMS else -12.0
    return Layer(sound, pattern, notes=notes, octave=octave, gain_db=gain, length=DEFAULT_LENGTH.get(sound, 1.0),
                 follow_energy=False, name=f"added {sound}")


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
        tag = genre.name if genre else "remix"
        out = f"{stem}_{tag}.wav"

    t0 = time.time()
    y = load(args.song)
    opts = TransformOptions(
        genre=genre, bpm=args.bpm, tempo=args.tempo, semitones=args.pitch,
        add=[parse_layer(s) for s in args.add], remove_drums=args.no_drums,
        effects=[e.strip() for e in args.fx.split(",") if e.strip()] if args.fx else [],
        ai_backend=args.ai, ai_mix=args.ai_mix, ai_prompt=args.ai_prompt, start=args.start, end=args.end,
    )
    result = transform(y, opts=opts, progress=lambda m: print(f"  {m}", file=sys.stderr))
    save(out, result.audio, result.sr)
    print(json.dumps(result.summary(), indent=2))
    print(f"wrote {out} in {time.time() - t0:.1f}s", file=sys.stderr)


def cmd_analyze(args) -> None:
    from .analysis import analyze
    from .audio import SR, load

    print(json.dumps(analyze(load(args.song), SR).summary(), indent=2))


def cmd_genres(args) -> None:
    for g in genre_lib.GENRES.values():
        lo, hi = g.bpm_range
        print(f"{g.name:10s} {lo:.0f}-{hi:.0f} BPM  {g.description}")
    print("\ninstruments for --add:", ", ".join(sorted(VOICES)))
    from .pipeline import EXTRA_EFFECTS

    print("effects for --fx:", ", ".join(EXTRA_EFFECTS))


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
    t.add_argument("--add", action="append", default=[], metavar="INSTRUMENT[:PATTERN[:NOTES]]",
                   help="layer in an instrument, e.g. --add banjo --add kick:X...X...X...X...")
    t.add_argument("--no-drums", action="store_true", help="strip the song's own drums")
    t.add_argument("--fx", help="comma-separated effects, e.g. reverb,echo,lofi")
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
