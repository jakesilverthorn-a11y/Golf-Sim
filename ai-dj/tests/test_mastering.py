"""Finishing a dance remix: loudness judged on the drops, tone steered towards club records, clean peaks."""

import numpy as np
import pytest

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


@pytest.mark.parametrize("change", [dict(rate=1.2), dict(semitones=2, formant=0, smooth=True), dict(semitones=-4, formant=-2, smooth=True)])
@pytest.mark.parametrize("ffmpeg_can", [True, False])  # some builds of ffmpeg come without the stretcher
def test_a_singer_in_the_middle_stays_in_the_middle(change, ffmpeg_can, monkeypatch):
    if not ffmpeg_can:
        monkeypatch.setattr(fx, "_RUBBERBAND", False)
    sr = 44100
    t = np.arange(4 * sr) / sr
    tone = sum(np.sin(2 * np.pi * 220 * h * t + 0.4 * np.sin(2 * np.pi * 5 * t)) / h for h in range(1, 8)) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t))
    room = np.random.default_rng(0).standard_normal(len(t))
    voice = (0.1 * np.stack([tone + 0.05 * room, tone - 0.05 * room])).astype(np.float32)
    x = fx.stretch_and_shift(voice, sr, **change)
    assert 10 * np.log10(np.mean((x[0] - x[1]) ** 2) / np.mean((x[0] + x[1]) ** 2)) < -15
    assert abs(x.shape[1] - len(t) / change.get("rate", 1.0)) < 0.05 * sr


def test_a_whisper_is_close_not_all_around():
    from djai.voice import whisper

    sr = 22050
    tone = 0.2 * np.sin(2 * np.pi * 600 * np.arange(2 * sr) / sr).astype(np.float32)
    x = whisper(np.stack([tone, tone]), sr)
    assert 10 * np.log10(np.mean((x[0] - x[1]) ** 2) / np.mean((x[0] + x[1]) ** 2)) < -6


@pytest.mark.parametrize("change", [dict(semitones=-4, formant=-2), dict(rate=0.9)])
def test_a_long_song_does_not_drift(change, monkeypatch):
    monkeypatch.setattr(fx, "_RUBBERBAND", False)
    sr = 22050
    t = np.arange(90 * sr) / sr
    clicks = (0.5 * np.sin(2 * np.pi * 300 * t) * np.exp(-(((t % 1.0) - 0.5) / 0.03) ** 2)).astype(np.float32)
    x = np.abs(fx.stretch_and_shift(np.stack([clicks, clicks]), sr, smooth=True, **change)[0])
    due = 88.5 / change.get("rate", 1.0)
    i, w = int(due * sr), int(0.3 * sr)
    assert abs(np.average(np.arange(-w, w), weights=x[i - w : i + w] ** 2)) < 0.015 * sr
