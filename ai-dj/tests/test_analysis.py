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


def test_a_detector_that_switches_between_counts_keeps_one_speed():
    from djai.analysis import _fill_beats

    p = 0.3
    fast = np.arange(400) * p
    for keep in (lambda i: i < 96 or i >= 200 or i % 2 == 0, lambda i: i % 2 == 0 or 300 <= i < 340):
        heard = np.array([t for i, t in enumerate(fast) if keep(i)])
        gaps = np.diff(_fill_beats(heard))
        assert gaps.max() / gaps.min() < 1.05  # one count from start to end
    drift = np.cumsum(np.linspace(0.5, 0.56, 200))  # a band slowing down is left alone
    assert np.allclose(_fill_beats(drift), drift)


def test_a_cross_rhythm_does_not_bend_the_beat():
    from djai.analysis import _fill_beats

    steady = np.arange(300) * 0.36
    heard = np.concatenate([steady[:120], steady[120] + np.arange(24) * 0.48, steady[152:]])  # 32 beats heard as 24
    assert np.allclose(_fill_beats(heard), steady, atol=0.01)


def test_half_time_bars_start_where_the_song_says():
    chords = [Chord(i, "maj") for i in range(12)]
    for pair in (0, 1):
        a = Analysis(bpm=200.0, beats=np.arange(48) * 0.3, downbeat=0, key_root=0, mode="major", chords=chords, duration=14.4, pair=pair)
        half = retime(a, 1.0, 0, 0.5)
        assert half.bars()[0][0] == a.bars()[pair][0]
        assert half.chords[0].root == chords[pair].root and half.chords[1].root == chords[pair + 2].root
        assert retime(a, 1.1).pair == pair


def test_song_lengths_where_the_note_readers_round_differently():
    from djai.analysis import ANALYSIS_SR, refine_with_stems

    n = 444411 * (44100 // ANALYSIS_SR)  # 868 frames from one, 869 from the other: this used to stop the remix
    t = np.arange(n) / 44100
    tone = np.tile((0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), (2, 1))
    a = Analysis(bpm=120.0, beats=np.arange(0, 20, 0.5), downbeat=0, key_root=0, mode="major", chords=[], duration=20.0)
    assert refine_with_stems(a, {k: tone for k in ("vocals", "drums", "bass", "other")}, 44100).chords
