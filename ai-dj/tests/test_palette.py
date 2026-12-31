import numpy as np
import pytest

from djai import palette, remix
from djai.analysis import Chord
from djai.instruments import VOICES, Layer
from djai.pipeline import _choose_palette

SR = 44100


def test_every_kit_uses_real_sounds():
    for kit in palette.KITS.values():
        for name in (*(x[0] for x in kit.lead), kit.chords[0], kit.texture[0], kit.ring):
            assert name in VOICES
        assert len(kit.texture[1]) == 16
    assert set(palette.HEARD) == set(palette.KITS)


def test_different_songs_get_different_drops():
    country = palette.choose({"acoustic guitar": 0.46, "slide guitar": 0.2, "strings": 0.11})
    soul = palette.choose({"electric guitar": 0.35, "brass": 0.14, "acoustic guitar": 0.04})
    assert country == ("acoustic guitar", "strings") and soul == ("electric guitar", "brass")
    assert palette.choose({"piano": 0.03, "synth": 0.02}) == (None, None)  # not sure: leave it to the style
    assert palette.choose({}) == (None, None)


def test_an_unnamed_guitar_counts_as_the_likeliest_kind():
    p = np.zeros(527)
    p[palette.GUITAR], p[141], p[143] = 0.6, 0.1, 0.04
    assert palette.choose(palette.rank(p)) == ("electric guitar", None)


@pytest.mark.parametrize("cents", [-30, 0, 17])
def test_tuning_is_measured(cents):
    t = np.arange(4 * SR) / SR
    y = sum(np.sin(2 * np.pi * f * 2 ** (cents / 1200) * t) for f in (220.0, 277.18, 329.63, 440.0))
    assert palette.tuning(np.stack([y, y]) * 0.1, SR) == pytest.approx(cents, abs=4)
    assert palette.tuning(np.zeros((2, SR * 2)), SR) == 0


def test_rhythm_follows_the_way_the_chorus_is_sung():
    for r in palette.RHYTHMS:
        assert len(r) == 16
        assert palette.pick_rhythm([[(i, 1, 60) for i, c in enumerate(r) if c != "."]] * 4) == r
    assert palette.pick_rhythm([]) == palette.RHYTHMS[0]
    assert len({palette.pick_rhythm([], number=n) for n in range(8)}) == len(palette.RHYTHMS)  # nothing to go by: the song's number decides
    assert palette.pick_rhythm([], number=5) == palette.pick_rhythm([], number=5)


def test_tune_fits_every_rhythm():
    chords = [Chord(2, "maj"), Chord(9, "maj"), Chord(11, "min"), Chord(7, "maj")]
    phrase = [[(0, 4, 62), (4, 4, 66), (8, 8, 69)]] * 4
    for r in palette.RHYTHMS:
        hops = tuple(i for i, c in enumerate(r) if c != ".")
        line = remix.anthem_line(phrase, 2, "major", chords, hops)
        assert [tuple(x[0] for x in bar) for bar in line] == [hops] * 3 + [hops[:-1]]
        assert all(at + n <= 16 for bar in line for at, n, _ in bar)
        assert line[3][-1][2] % 12 in {(chords[3].root + o) % 12 for o in (0, 4, 7)}  # comes to rest on the chord


def test_second_instrument_waits_for_the_last_drop():
    S = remix.Section
    secs = [S(0, 8, 2, kind="lift"), S(8, 24, 3, kind="drop"), S(24, 32, 1, kind="verse"), S(32, 56, 3, kind="drop"), S(56, 58, 1, kind="ring")]
    saw = Layer("supersaw", remix.ANTHEM, notes="C", octave=3, gain_db=-1, bars=[*range(8, 24), *range(32, 56)], name="chord body")
    out = remix.dress([saw], secs, palette.Palette("piano", "strings", palette.RHYTHMS[2], front=True))
    by = {l.name: l for l in out}
    assert min(by["strings chords"].bars) == 32 and min(by["piano chords"].bars) == 8
    assert by["piano chords"].pattern == by["chord body"].pattern == palette.RHYTHMS[2]  # everybody hits together
    assert by["chord body"].gain_db == saw.gain_db - 4
    assert remix.dress([saw], secs, palette.Palette()) == [saw]
    # heard in the song rather than asked for: the style keeps the lead, or all styles would sound alike
    shy = {l.name: l for l in remix.dress([saw], secs, palette.Palette("piano", "strings", palette.RHYTHMS[2]))}
    assert shy["chord body"].gain_db == saw.gain_db
    assert round(by["piano chords"].gain_db - shy["piano chords"].gain_db, 6) == -remix.COLOUR + 0 == 8


def test_drop_sound_can_be_chosen_by_hand():
    y = np.zeros((2, SR), dtype=np.float32)
    assert _choose_palette("brass", y, SR, print) == palette.Palette("brass", front=True)
    assert _choose_palette("style", y, SR, print) == palette.Palette(voiced=False)
    assert _choose_palette("match", y, SR, lambda m: None).main is None  # no neural models in tests
    with pytest.raises(ValueError):
        _choose_palette("kazoo", y, SR, print)


def test_leads_are_as_loud_as_each_other():
    from djai.instruments import render_note
    level = [np.sqrt(np.mean((palette.match_gain(s, "anthem") * render_note(s, SR, (440.0,), 0.3)[:, : int(0.35 * SR)]) ** 2)) for s in ("piano", "brass", "strings", "anthem")]
    assert max(level) / min(level) < 1.1


def test_a_sharp_recording_is_moved_into_tune(song):
    from djai import effects as fx
    from djai.genres import get
    from djai.pipeline import TransformOptions, transform

    y, sr = song if isinstance(song, tuple) else (song, SR)
    sharp = fx.stretch_and_shift(y, sr, 1.0, 0.25)
    r = transform(sharp, sr, TransformOptions(genre=get("country")))
    assert any("cents sharp" in n for n in r.notes)
