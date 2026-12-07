import numpy as np

from djai.analysis import Analysis, Chord, extend_grid, retime


def test_tempo_key_and_chords(song_analysis):
    a = song_analysis
    assert abs(a.bpm - 100) < 2.5
    assert a.key == "G major"
    assert [c.name for c in a.chords[:4]] == ["G", "D", "Em", "C"]


def test_downbeats_land_on_true_bar_lines(song_analysis):
    a = song_analysis
    bar_starts = np.array([bar[0] for bar in a.bars()])
    truth = 0.25 + np.arange(8) * 2.4  # 4 beats at 100 BPM
    err = [np.min(np.abs(bar_starts - t)) for t in truth]
    assert max(err) < 0.04


def test_extend_grid_covers_track():
    g = extend_grid(np.array([1.0, 1.5, 2.0, 2.5]), duration=4.0)
    assert g[0] < 0.5 and g[-1] >= 4.0
    assert np.allclose(np.diff(g), 0.5)


def _toy():
    beats = np.arange(0, 20, 0.5)
    chords = [Chord(i % 12, "maj") for i in range(10)]
    return Analysis(bpm=120, beats=beats, downbeat=1, key_root=0, mode="major", chords=chords, duration=20)


def test_retime_scales_and_transposes():
    r = retime(_toy(), rate=2.0, semitones=2)
    assert r.bpm == 240 and r.key == "D major"
    assert np.allclose(r.beats[:3], [0, 0.25, 0.5])
    assert r.chords[0].root == 2


def test_retime_double_time_keeps_chords_on_their_bars():
    a = _toy()
    r = retime(a, rate=1.0, beat_mult=2.0)
    assert r.bpm == 240
    # every original bar start must still carry that bar's chord
    starts = {round(b[0], 6): c.root for b, c in zip(r.bars(), r.chords)}
    for b, c in zip(a.bars(), a.chords):
        assert starts.get(round(b[0], 6)) == c.root


def test_retime_half_time():
    r = retime(_toy(), rate=1.0, beat_mult=0.5)
    assert r.bpm == 60
    assert np.allclose(np.diff(r.beats[:4]), 1.0)
