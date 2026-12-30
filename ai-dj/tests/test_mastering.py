"""Finishing a dance remix: loudness judged on the drops, tone steered towards club records, clean peaks."""

import numpy as np

from djai import effects as fx

SR = 44100


def _beat(seconds=8.0, level=0.5):
    t = np.arange(int(seconds * SR)) / SR
    kick = np.sin(2 * np.pi * 55 * t) * np.exp(-(t % 0.5) * 12)
    hiss = np.random.default_rng(0).standard_normal(len(t)) * 0.15
    return np.tile((level * (kick + hiss)).astype(np.float32), (2, 1))


def test_limiter_holds_the_ceiling_and_leaves_quiet_music_alone():
    y = _beat(level=1.6)
    out = fx.limit(y, SR, ceiling=0.9)
    assert out.shape == y.shape and np.abs(y).max() > 1.2 and np.abs(out).max() <= 0.9001
    quiet = y * 0.2
    assert np.allclose(fx.limit(quiet, SR, ceiling=0.9), quiet, atol=1e-4)


def test_tone_moves_towards_club_records_but_never_far():
    y = _beat()
    out, moves = fx.match_tone(y, SR, y, strength=0.75, most=4.0)
    far = lambda x: np.abs(fx.band_levels(x, SR) - np.array(fx.CLUB_TONE)).mean()  # noqa: E731
    assert far(out) < far(y) and np.abs(moves).max() <= 4.0


def test_club_master_sets_the_drop_level_and_keeps_the_verse_quieter():
    y = np.concatenate([_beat(level=0.1), _beat(level=0.5)], axis=1)
    n = y.shape[1] // 2
    out = fx.club_master(y, SR, [(n, 2 * n)], drop_db=-10.0)
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x.mean(0) ** 2)))  # noqa: E731
    assert abs(db(out[:, n:]) + 10) < 1.5 and db(out[:, :n]) < db(out[:, n:]) - 6
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0


def test_cymbals_are_wide_and_lose_nothing_in_mono():
    from djai.instruments import AIRY, _render_voice, render_note

    for sound in AIRY:
        x, one = render_note(sound, 44100, (), 0.3), _render_voice(sound, 44100, (), 300)
        assert np.allclose(x.mean(axis=0), one * 0.7071, atol=1e-5)
        side = (x[0] - x[1]) / 2
        assert -10 < 10 * np.log10(np.mean(side**2) / np.mean(x.mean(axis=0) ** 2)) < 0
