"""Generate a short test song (piano chords, melody, bass and drums) so the DJ can be tried without music files."""

from __future__ import annotations

import numpy as np

from djai.analysis import Chord
from djai.instruments import Layer, render_layers
from djai.analysis import Analysis


def make_song(bpm: float = 100.0, bars: int = 12, sr: int = 44100, key_root: int = 7) -> np.ndarray:
    """A I-V-vi-IV pop song in G major (by default)."""
    beat = 60.0 / bpm
    lead_in = 0.25
    beats = lead_in + np.arange(bars * 4 + 8) * beat
    prog = [Chord(key_root, "maj"), Chord((key_root + 7) % 12, "maj"), Chord((key_root + 9) % 12, "min"), Chord((key_root + 5) % 12, "maj")]
    a = Analysis(bpm=bpm, beats=beats, downbeat=0, key_root=key_root, mode="major", chords=[prog[i % 4] for i in range(bars + 2)])
    n = int((lead_in + bars * 4 * beat + 1.0) * sr)
    layers = [
        Layer("piano", "x.......x.......", notes="C", octave=3, gain_db=-4, length=8, follow_energy=False),
        Layer("lead", "x...x.x.x...x...", notes="A", octave=4, gain_db=-10, length=2, follow_energy=False),
        Layer("upright", "x.......x.......", notes="R5", octave=1, gain_db=-4, length=6, follow_energy=False),
        Layer("kick", "X.......X.......", gain_db=-3, follow_energy=False),
        Layer("snare", "....X.......X...", gain_db=-8, follow_energy=False),
        Layer("hat", "x.x.x.x.x.x.x.x.", gain_db=-16, follow_energy=False),
    ]
    mix, _ = render_layers(layers, a, sr, n)
    return 0.8 * mix / np.abs(mix).max()


if __name__ == "__main__":
    import sys

    from djai.audio import save

    save(sys.argv[1] if len(sys.argv) > 1 else "demo_song.wav", make_song())
