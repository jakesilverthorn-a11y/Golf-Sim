import numpy as np
import pytest

from djai import timing

SR = 44100
BEATS = np.arange(33) * 0.48


def _sing(starts, length=0.2, total=16.0):
    y = np.zeros(int(total * SR), np.float32)
    for i, s in enumerate(starts):
        t = np.arange(int(length * SR)) / SR
        note = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 12))
        y[int(s * SR) : int(s * SR) + len(t)] += note * np.clip(t / 0.005, 0, 1) * np.clip((length - t) / 0.03, 0, 1) * 0.2
    return np.stack([y, y])


def test_loose_singing_lands_on_the_beat_and_keeps_its_length():
    late = np.random.default_rng(3).uniform(0.01, 0.07, 28)
    y = _sing(BEATS[2:30] + late)
    out, moved = timing.tighten(y, SR, BEATS, 1.0)
    assert out.shape == y.shape and 0.02 < moved < 0.06

    def error(x):
        on, _ = timing.syllables(x, SR)
        return np.array([np.abs(BEATS - t).min() for t in on])
    before, after = error(y), error(out)
    assert len(after) == pytest.approx(28, abs=1)
    assert np.median(before) > 0.03 and np.median(after) < 0.012 and np.percentile(after, 90) < 0.025


def test_singing_already_in_time_or_unwanted_is_left_alone():
    assert np.abs(timing.choose_shifts(BEATS[2:20], BEATS)).max() < 1e-9
    y = _sing(BEATS[2:30] + 0.05)
    assert timing.tighten(y, SR, BEATS, 0.0)[0] is y
    silent = np.zeros_like(y)
    assert timing.tighten(silent, SR, BEATS, 1.0)[0] is silent


def test_close_syllables_never_swap_or_race():
    on = np.sort(np.random.default_rng(0).uniform(1, 14, 60))
    on = on[np.r_[True, np.diff(on) > 0.08]]
    move = timing.choose_shifts(on, BEATS)
    assert np.abs(move).max() <= timing.LONGEST + 1e-9
    ratio = np.diff(on + move) / np.diff(on)
    assert ratio.min() > 0.4 and ratio.max() < 2.1


def test_words_inside_a_phrase_keep_some_of_their_own_feel():
    on = np.array([1.0, 1.3, 1.6, 5.0, 5.3, 5.6])
    out = timing._phrased(on, np.array([0.04, 0.02, 0.06, -0.03, -0.03, -0.03]))
    assert out[0] == pytest.approx(0.04) and 0.02 < out[1] < 0.04 < out[2] < 0.06
    assert np.allclose(out[3:], -0.03)
