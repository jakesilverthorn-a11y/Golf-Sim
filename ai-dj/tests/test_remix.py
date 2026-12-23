"""The remix engine: everything moves together, on the grid, with a sensible arrangement."""

import numpy as np
import pytest

from djai import genres, remix, warp
from djai.analysis import Analysis, Chord, _bar_chords, beat_offset, smooth_beats

SR = 44100


def clicks(times, length, amp=1.0):
    y = 0.001 * np.random.default_rng(0).standard_normal((2, int(length * SR))).astype(np.float32)
    k = np.arange(400)
    c = amp * np.exp(-k / 60) * np.sin(0.4 * k)
    for t in times:
        i = int(t * SR)
        y[:, i : i + 400] += c[: y.shape[1] - i]
    return y


def heard(y, t):
    a = int((t - 0.06) * SR)
    seg = np.abs(y[0, a : a + int(0.12 * SR)])
    return (a + np.argmax(seg > 0.4 * seg.max())) / SR


def human_beats(n=72, period=0.52):
    gaps = period + np.random.default_rng(1).normal(0, 0.008, n) + 0.01 * np.sin(np.arange(n) / 12)
    return 0.3 + np.r_[0, np.cumsum(gaps)]


@pytest.mark.skipif(not warp.available(), reason="needs pedalboard")
def test_wandering_performance_lands_on_a_steady_grid():
    played = human_beats()
    y = clicks(played, played[-1] + 1)
    grid = 0.25 + np.arange(len(played)) * 60 / 128
    src, dst = warp.time_map(played, grid, y.shape[1] / SR)
    out = warp.warp(y, SR, src, dst)
    err = np.array([heard(out, t - dst[0]) - (t - dst[0]) for t in grid])
    assert np.abs(err).max() < 0.015


def _song(bars=40):
    """Quiet 8-bar intro, sung verse, loud chorus, verse, chorus - at a human, uneven tempo."""
    beats = human_beats(bars * 4)
    n = int((beats[-1] + 0.5) * SR)
    t = np.arange(n) / SR
    level = np.zeros(n)
    sung = np.zeros(n)
    for i, (lv, vo) in enumerate([(0.1, 0), (0.25, 0.5), (0.8, 1), (0.25, 0.5), (0.8, 1)]):
        a, b = int(beats[i * 32] * SR), int(beats[min((i + 1) * 32, len(beats) - 1)] * SR)
        level[a:b], sung[a:b] = lv, vo
    tone = lambda f: np.stack([np.sin(2 * np.pi * f * t)] * 2).astype(np.float32)  # noqa: E731
    stems = {"vocals": 0.25 * sung * tone(440), "drums": clicks(beats[:-1], n / SR + 0.01)[:, :n] * level * 0.5,
             "bass": 0.2 * level * tone(98), "other": 0.2 * np.maximum(level, 0.1) * tone(392)}
    stems = {k: v.astype(np.float32) for k, v in stems.items()}
    a = Analysis(bpm=60 / float(np.median(np.diff(beats))), beats=beats, downbeat=0, key_root=7, mode="major",
                 chords=[Chord(7, "maj")] * bars, duration=n / SR)
    return stems, a


@pytest.fixture(scope="module")
def song40():
    return _song()


def _build(song40, **kw):
    stems, a = song40
    seen = {}

    def spy(v, an):
        seen["vocals"], seen["a"] = v, an
        return v

    mix, final, secs = remix.build({k: v.copy() for k, v in stems.items()}, SR, a, genres.get("edm"), [], rate=1.1,
                                   beat_mult=1.0, builds=True, voice=spy, **kw)
    return mix, final, secs, seen


def test_singer_speeds_up_with_everything_else(song40):
    stems, a = song40
    mix, final, _, seen = _build(song40)
    assert final.bpm == pytest.approx(a.bpm * 1.1, rel=0.002)
    assert np.std(np.diff(final.beats)) < 1e-6  # perfectly steady
    assert seen["vocals"].shape[1] == pytest.approx(stems["vocals"].shape[1] / 1.1, rel=0.01)
    env = np.abs(seen["vocals"][0])
    start = np.argmax(env > 0.05) / SR  # the singer enters at bar 8 of the new grid
    assert start == pytest.approx(seen["a"].bars()[8][0], abs=0.03)


def test_arrangement_follows_the_song(song40):
    _, _, secs, _ = _build(song40)
    at = lambda bar: next(s.level for s in secs if s.start <= bar < s.end)  # noqa: E731
    assert at(2) == 0  # the song's own quiet intro is left alone
    assert at(20) == 3 and at(36) == 3  # choruses are full
    assert 1 <= at(10) < 3  # verses are lighter


def test_extended_intro_leads_into_the_singing_without_dropping_the_beat(song40):
    _, final, secs, _ = _build(song40, intro=16, outro=8)
    level = [s.level for s in secs for _ in range(s.start, s.end)]
    assert len(level) == len(final.bars()) == 16 + 32 + 8  # the old 8-bar intro became the new one's bed
    assert min(level[:24]) >= 1 and min(level[16:24]) >= 2
    mix, final, _, _ = _build(song40, intro=16, outro=8)
    bars = final.bars()
    kicks = [np.abs(mix[0, int(b[0] * SR) : int(b[0] * SR) + 4000]).max() for b in bars[8:24]]
    assert min(kicks) > 0.05


def test_chords_do_not_flicker():
    times = np.arange(0, 32, 0.02)
    bars = [np.arange(5) * 0.5 + 2 * i for i in range(16)]
    C = np.zeros((12, len(times)))
    for i, r in enumerate([0, 0, 5, 5, 7, 7, 0, 0] * 2):
        sel = (times >= 2 * i) & (times < 2 * i + 2)
        for iv in (0, 4, 7):
            C[(r + iv) % 12, sel] = 1
    C[9, (times >= 2) & (times < 4)] = 0.7  # a passing melody note in bar 1
    got = [c.root for c in _bar_chords(C, times, bars, 0, "major")]
    assert got == [0, 0, 5, 5, 7, 7, 0, 0] * 2


def test_beat_offset_and_smoothing():
    beats = 0.5 + np.arange(40) * 0.5
    assert beat_offset(clicks(beats - 0.024, 21), SR, beats) == pytest.approx(-0.024, abs=0.006)
    assert beat_offset(np.zeros((2, 21 * SR), np.float32), SR, beats) == 0.0
    rough = beats + np.random.default_rng(0).normal(0, 0.012, 40)
    assert np.std(np.diff(smooth_beats(rough))) < 0.4 * np.std(np.diff(rough))
