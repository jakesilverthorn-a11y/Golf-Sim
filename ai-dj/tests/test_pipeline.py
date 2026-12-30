import numpy as np
import pytest

from djai import genres
from djai.cli import parse_layer
from djai.pipeline import TransformOptions, choose_rate, transform

SR = 44100


@pytest.mark.parametrize("bpm,lo,hi,expect_rate,expect_mult", [
    (126, 124, 130, 1.0, 1.0),     # already in range
    (100, 124, 130, 1.24, 1.0),    # speed up
    (64, 124, 130, 1.0, 2.0),      # ballad counted in double time, not sped up 2x
    (60, 124, 130, 126.96 / 120, 2.0),  # aims for the middle of the range
    (115.8, 126, 130, 127.98 / 115.8, 1.0),
    (115.8, 170, 176, 1.35, 1.0),  # never faster drums over a slowed-down singer
    (170, 84, 96, 1.0, 0.5),       # drum & bass tempo felt as half time
])
def test_choose_rate(bpm, lo, hi, expect_rate, expect_mult):
    rate, mult = choose_rate(bpm, lo, hi)
    assert mult == expect_mult
    assert rate == pytest.approx(expect_rate, rel=0.01)


@pytest.mark.parametrize("name", list(genres.GENRES))
def test_every_genre_renders(song, song_analysis, name):
    g = genres.GENRES[name]
    res = transform(song, SR, TransformOptions(genre=g))
    out = res.audio
    assert out.shape[0] == 2 and np.isfinite(out).all()
    assert np.abs(out).max() <= 1.0
    assert np.sqrt(np.mean(out ** 2)) > 0.05  # not silent
    lo, hi = g.bpm_range
    assert lo * 0.97 <= res.final.bpm <= hi * 1.03 or abs(np.log(res.rate)) >= np.log(1.34)
    assert out.shape[1] / SR == pytest.approx(song.shape[1] / SR / res.rate, rel=0.03)


def test_manual_tempo_pitch_instruments_and_fx(song):
    res = transform(song, SR, TransformOptions(
        tempo=0.8, semitones=-2, add=[parse_layer("banjo"), parse_layer("kick:X...X...X...X...")],
        effects=["reverb", "echo"],
    ))
    assert res.final.key == "F major"
    assert res.audio.shape[1] / SR == pytest.approx(song.shape[1] / SR / 0.8, rel=0.03)


def test_target_bpm(song):
    res = transform(song, SR, TransformOptions(bpm=120))
    assert res.final.bpm == pytest.approx(120, rel=0.01)


def test_parse_layer_errors():
    with pytest.raises(SystemExit):
        parse_layer("kazoo")
    layer = parse_layer("bass:x.x.x.x.x.x.x.x.:R8")
    assert layer.notes == "R8" and len(layer.pattern) == 16


def test_genre_aliases():
    assert genres.get("Hip-Hop").name == "hiphop"
    assert genres.get("dance").name == "edm"
    with pytest.raises(KeyError):
        genres.get("polka-metal")


def test_fast_songs_land_at_a_dance_tempo():
    for lo, hi in ((124, 130), (126, 131)):
        for bpm in range(hi, 210):
            rate, mult = choose_rate(bpm, lo, hi)
            assert 0.94 * lo <= bpm * mult * rate <= hi + 0.5, (bpm, rate, mult)  # the voice only stretches so far


def test_tropical_moves_a_slow_song_on_instead_of_dragging_it():
    from djai.pipeline import rate_for
    g = genres.get("tropical_house")
    rate, mult = rate_for(133.8, g)  # a song of 67, counted double
    assert mult == 0.5 and 133.8 * mult * rate == pytest.approx(80, abs=0.5)
    assert rate_for(116, g)[1] == 1.0 and 98 <= 116 * rate_for(116, g)[0] <= 108


def test_the_key_follows_the_speed_a_little():
    from djai.pipeline import natural_key
    for root in range(12):
        assert natural_key(1.0, root) == natural_key(1.04, root) == natural_key(0.97, root) == 0
        assert 0 <= natural_key(1.12, root) <= 1 and natural_key(1.2, root) in (1, 2) and natural_key(1.35, root) == 2
        assert -1 <= natural_key(0.89, root) <= 0 and natural_key(0.8, root) in (-1, -2)
