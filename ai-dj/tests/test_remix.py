"""The remix engine: everything moves together, on the grid, with a sensible arrangement."""

from dataclasses import replace

import librosa
import numpy as np
import pytest

from djai.pipeline import choose_rate
from djai import effects as fx
from djai import analysis, genres, remix, warp
from djai.instruments import Layer, render_layers
from djai.analysis import Analysis, Chord, _bar_chords, beat_offset, look_ahead, smooth_beats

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


def _build(song40, genre="country", **kw):
    stems, a = song40
    seen = {}

    def spy(v, an):
        seen["vocals"], seen["a"] = v, an
        return v

    mix, final, secs = remix.build({k: v.copy() for k, v in stems.items()}, SR, a, genres.get(genre), [], rate=1.1,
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
    _, final, secs, _ = _build(song40, "country", intro=16, outro=8)
    level = [s.level for s in secs for _ in range(s.start, s.end)]
    assert len(level) == len(final.bars()) == 16 + 32 + 8  # the old 8-bar intro became the new one's bed
    assert min(level[:24]) >= 1 and min(level[16:24]) >= 2


def _loud(x, bars, lo, hi):
    return 10 * np.log10(np.mean(x[:, int(bars[lo][0] * SR) : int(bars[hi - 1][-1] * SR)] ** 2))


def test_dance_remix_climbs_from_a_bare_verse_to_the_drop(song40):
    mix, final, secs, _ = _build(song40, "edm")
    bars = final.bars()
    kinds = [s.kind for s in secs]
    assert kinds == ["intro", "verse", "lift", "build", "drop", "intro", "lift", "build", "drop", "end", "ring"]  # eight bars before the second chorus: all lift
    each = remix.loudness_of_bars(mix, SR, bars)  # as ears weigh it: a build has no bass, and is not quieter for that
    loud = {k: float(np.median(each[s.start : s.end])) for k, s in zip(kinds[:5], secs)}
    assert loud["verse"] < loud["lift"] < loud["build"] < loud["drop"]
    assert 4 < loud["drop"] - loud["verse"] < 9  # a climb, not a cliff


def test_verses_have_no_drums_and_choruses_no_kick():
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, kind="lift"), S(16, 24, 2, True, "build"), S(24, 40, 3, kind="drop")]
    parts = remix._club_parts(genres.get("edm").layers, secs, [], "festival")
    def playing(bar, role):
        return {l.sound for l in parts if remix.role(l.sound) == role and bar in l.bars and l.sound != "riser"}
    assert not playing(3, "drums") and not playing(3, "bass") and playing(3, "music")
    assert "clap" in playing(10, "drums") and "kick" not in playing(10, "drums")
    assert not playing(23, "drums") and not playing(23, "music")  # the held breath before the drop
    assert "clubkick" in playing(24, "drums") and "clubkick" not in playing(31, "drums") and "clubkick" in playing(32, "drums")


def test_form_is_whole_phrases_and_her_line_returns_in_the_drop():
    S = remix.Section
    plan = [S(0, 8, 0), S(8, 24, 2), S(24, 40, 3), S(40, 56, 2), S(56, 72, 3), S(72, 75, 1)]
    f = remix.make_form(plan, 7, 75, 16, 16, True, 16, {24: 28})
    assert all((s.end - s.start) % 4 == 0 for s in f.sections if s.kind != "ring")
    assert f.sections[-1].kind == "ring"  # a DJ outro fades too
    assert len(f.order) == len(f.sung) == f.sections[-1].end
    drop = next(s for s in f.sections if s.kind == "drop")
    # the riff alone, then the whole chorus sung straight through: never four bars on repeat
    assert f.order[drop.start : drop.start + 8] == [28, 29, 30, 31] * 2
    assert f.order[drop.start + 8 : drop.start + 24] == list(range(24, 40))
    assert f.sung[drop.start : drop.start + 24] == [False] * 8 + [True] * 16
    before = next(s for s in f.sections if s.kind == "lift").start
    assert f.order[before : drop.start] == list(range(24, 40))  # and the whole chorus is what builds up to it
    assert not any(f.sung[:16])
    assert f.order[16] == 8 and f.sung[16]  # the verse follows the DJ intro directly


def test_dull_vocal_is_brightened():
    rng = np.random.default_rng(0)
    from djai import effects as fx
    v = fx.lowpass(rng.standard_normal((2, SR * 4)).astype(np.float32) * 0.1, SR, 700, order=2)
    out = remix._match_tone(v, SR)
    top = lambda x: _loud_band(x, 3000, 6000) - _loud_band(x, 300, 1000)  # noqa: E731
    assert out.shape == v.shape and top(out) > top(v) + 4


def _loud_band(x, lo, hi):
    p = np.abs(np.fft.rfft(x[0])) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum())


def test_drop_lead_is_the_sung_melody():
    beats = np.arange(17) * 0.5
    a = Analysis(bpm=120, beats=beats, downbeat=0, key_root=0, mode="major", chords=[Chord(0, "maj")] * 4, duration=8.5)
    t = np.arange(int(8.5 * SR)) / SR
    hz = np.where((t % 2) < 1, 261.63, 329.63)  # C then E in every bar
    ph = 2 * np.pi * np.cumsum(hz) / SR
    v = sum(np.sin(k * ph) / k for k in (1, 2, 3)) * 0.2
    hooks, melody = remix.find_hooks(np.stack([v, v]).astype(np.float32), SR, a, [remix.Section(0, 4, 3)])
    assert hooks == {0: 0}
    assert {n[2] for b in range(4) for n in melody[b]} == {60, 64}


def test_vocal_is_evened_out_and_the_echo_ducks():
    t = np.arange(SR * 6) / SR
    level = np.where(t < 3, 0.08, 0.3)
    v = np.stack([level * np.sin(2 * np.pi * 300 * t) * (np.sin(2 * np.pi * 2 * t) > -0.5)] * 2).astype(np.float32)
    out = remix._level_vocal(v, SR)
    db = lambda x: 10 * np.log10(np.mean(x ** 2))  # noqa: E731
    before, after = (db(x[:, 4 * SR :]) - db(x[:, SR : 2 * SR]) for x in (v, out))
    assert after < 0.75 * before
    a = Analysis(bpm=120, beats=np.arange(12) * 0.5, downbeat=0, key_root=0, mode="major", chords=[], duration=6)
    assert db(remix._vocal_space(out, SR, a, 0.25, [])) < db(out) - 10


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


def test_bass_never_drops_below_what_speakers_can_play():
    from djai.instruments import Layer, render_layers
    a = Analysis(bpm=120, beats=np.arange(5) * 0.5, downbeat=0, key_root=2, mode="major", chords=[Chord(2, "maj")], duration=2)
    y, _ = render_layers([Layer("sub", "X...............", octave=1, length=15, follow_energy=False)], a, SR, 2 * SR)
    p = np.abs(np.fft.rfft(y[0]))
    assert np.fft.rfftfreq(2 * SR, 1 / SR)[np.argmax(p)] == pytest.approx(73.4, abs=1)  # D2, not 37 Hz


def test_tropical_house_builds_up_the_way_kygo_does():
    g = genres.get("kygo")
    assert g.name == "tropical_house" and g.bpm_range[0] <= 100 <= g.bpm_range[1]
    S = remix.Section
    secs = [S(0, 8, 1, kind="intro"), S(8, 24, 1, kind="verse"), S(24, 32, 2, kind="lift"), S(32, 40, 2, True, "build"),
            S(40, 48, 3, kind="drop"), S(48, 64, 1, kind="verse"), S(64, 80, 3, kind="drop")]
    parts = remix._club_parts(g.layers, secs, [], g.form)
    at = lambda b: {l.sound for l in parts if b in l.bars}  # noqa: E731
    assert not at(9) & {"kick", "snap", "tambourine", "sub", "bass"} and "warmpiano" in at(9)
    assert "bass" not in at(30) and {"bass", "sub", "kick", "tambourine", "strings", "warmpiano"} <= at(40)
    assert "snap" not in at(40) and "snap" in at(44)  # percussion arrives piece by piece
    assert not at(39) - {"riser", "strings", "warmpiano"}  # one bar of breath before the drop: no beat, no bass, but never a hole
    assert "kick" in at(52) and "bass" not in at(52)  # the second verse keeps a light beat
    bounce = [l.pattern for l in parts if 40 in l.bars and l.sound in ("bass", "strings") and l.length < 3]
    assert len(set(bounce)) == 1 and bounce[0][0] == "."  # chords and bass move together, off the kick
    assert "supersaw" not in {l.sound for l in parts}


def test_tropical_riff_is_her_tune_with_leaps_and_fits_the_chords():
    phrase = [[(0, 16, 62)], [(0, 8, 62), (8, 8, 64)], [(0, 8, 62), (8, 8, 73)], [(0, 16, 64)]]
    chords = [Chord(7, "maj"), Chord(9, "maj"), Chord(11, "min"), Chord(2, "maj")]
    riff = remix.tropical_riff(phrase, 2, "major", chords)
    notes = [m for bar in riff for _, _, m, _ in bar]
    assert len(set(notes)) >= 4 and 5 <= max(notes) - min(notes) <= 19  # a tune narrower than this is a drone
    for bar, c in zip(riff, chords):
        tones = {(c.root + o) % 12 for o in (0, 4 if c.quality == "maj" else 3, 7)}
        assert all((m - t) % 12 not in (1, 11) for _, _, m, _ in bar for t in tones)
    assert any(at % 4 in (1, 3) for bar in riff for at, *_ in bar)
    assert riff[3][-1][3] < riff[3][-1][2] and all(f is None for bar in riff[:3] for *_, f in bar)  # one closing slide
    assert remix.tropical_riff([[], [], [], []], 2, "major", chords) == [[], [], [], []]


def test_glide_line_slides_between_notes():
    from djai.instruments import glide_line
    y = glide_line([(0.0, 0.5, 69, None), (0.5, 0.6, 76, 69)], SR, 2 * SR)
    def hz(t):
        x = y[0, int(t * SR) : int((t + 0.08) * SR)] * np.hanning(int((t + 0.08) * SR) - int(t * SR))
        return np.argmax(np.abs(np.fft.rfft(x, 1 << 17))) * SR / (1 << 17)
    assert hz(0.3) == pytest.approx(440, rel=0.02) and hz(0.6) == pytest.approx(659, rel=0.03)
    assert hz(1.02) < 480  # falls at the end
    assert np.abs(np.diff(y[0])).max() < 0.25 and np.abs(y[:, int(1.8 * SR) :]).max() < 1e-3  # no clicks, no hanging note


def test_dance_remix_ends_on_the_last_line_and_rings_out(song40):
    S = remix.Section
    plan = [S(0, 8, 0), S(8, 24, 2), S(24, 40, 3), S(40, 56, 2), S(56, 72, 3), S(72, 82, 1)]
    f = remix.make_form(plan, 7, 82, 0, 0, True, 16, {24: 28}, 78, 81)
    end, ring = f.sections[-2:]
    assert (end.kind, ring.kind) == ("end", "ring")
    assert f.order[end.start : end.end][-1] == 78 and all(f.sung[end.start : end.end])  # her very last word
    assert f.order[ring.start : ring.end] == [79, 80]  # then the recording's own tail
    mix, final, secs, _ = _build(song40, "edm")
    n = int(final.bars()[secs[-1].end - 1][-1] * SR)
    level = lambda a, b: np.sqrt(np.mean(mix[:, n - int(a * SR) : n - int(b * SR)] ** 2))  # noqa: E731
    assert level(0.2, 0.0) < 0.03 * level(5, 4)  # faded, not cut


def test_ring_out_copes_with_audio_that_stops_early():
    mix = np.ones((2, 1000), dtype=np.float32)
    remix._ring_out(mix, 600, 1040)
    assert mix[0, 599] == 1 and abs(mix[0, -1]) < 1e-6


def test_avicii_style_goes_from_guitar_to_piano_and_saws():
    g = genres.get("Avicii")
    assert g.name == "progressive_house" and 122 <= g.bpm_range[0] and g.bpm_range[1] <= 128
    S = remix.Section
    secs = [S(0, 8, 1, kind="intro"), S(8, 24, 1, kind="verse"), S(24, 32, 2, kind="lift"), S(32, 40, 2, True, "build"), S(40, 56, 3, kind="drop")]
    parts = remix._club_parts(g.layers, secs, [], g.form)
    at = lambda b: {l.sound for l in parts if b in l.bars}  # noqa: E731
    assert at(2) == {"strum", "pad"} and "strum" in at(9) and not at(9) & {"kick", "clap", "bass", "supersaw"}
    assert {"kick", "piano", "strum"} <= at(28) and "bass" not in at(28)
    assert "kick" not in at(35) and not at(39)  # the build has no kick, its last bar has nothing
    assert {"clubkick", "clap", "bass", "piano", "supersaw", "strum"} <= at(40)


def test_drop_lead_is_the_songs_tune_on_one_rhythm():
    phrase = [[(0, 16, 62)], [(0, 8, 62), (8, 8, 64)], [(0, 8, 62), (8, 8, 73)], [(0, 16, 64)]]
    for mode, chords in (("major", [Chord(7, "maj"), Chord(9, "maj"), Chord(11, "min"), Chord(2, "maj")]),
                         ("minor", [Chord(2, "min"), Chord(10, "maj"), Chord(5, "maj"), Chord(0, "maj")])):
        line = remix.anthem_line(phrase, 2, mode, chords)
        assert all(tuple(at for at, _, _ in bar) == remix.HOPS for bar in line[:3]) and line[3][-1][:2] == (12, 4)  # the last bar lands and holds
        assert [i for i, c in enumerate(genres.ANTHEM) if c != "."] == list(remix.HOPS)  # lead and chords hit together
        for bar, c in zip(line, chords):
            tones = {(c.root + o) % 12 for o in (0, 4 if c.quality == "maj" else 3, 7)}
            assert all((m - t) % 12 not in (1, 11) for _, _, m in bar for t in tones)
        assert np.mean([abs(m - 62.5) <= 3 for at, _, m in line[0]]) == 1  # still her melody
    assert remix.anthem_line([[]] * 4, 2, "major", chords) == [[]] * 4


@pytest.mark.parametrize("name", ["edm", "avicii", "country edm"])
def test_big_drop_stops_for_the_crowd_then_grows(name):
    g = genres.get(name)
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, kind="lift"), S(16, 24, 2, True, "build"), S(24, 40, 3, kind="drop"), S(40, 44, 1, kind="intro")]
    parts = remix._club_parts(g.layers, secs, [], g.form)
    at = lambda b: {l.sound for l in parts if b in l.bars}  # noqa: E731
    assert {"clubkick", "clap", "bass", "supersaw"} <= at(24) and "pad" not in at(24)
    # she leads in on bar eight: drums and bass stop, the riff plays on; then everything lands again
    assert not at(31) & {"clubkick", "clap", "bass", "ride"} and "supersaw" in at(31) and {"clubkick", "ride", "impact", "bass"} <= at(32)
    assert not any(b in l.bars for b in range(16, 24) for l in parts if l.sound in ("sub", "bass", "clubkick"))  # no low end in the build
    assert "ride" not in at(24) and "uplifter" in at(19)
    form = remix.make_form([S(0, 8, 0), S(8, 24, 2), S(24, 40, 3), S(40, 56, 2), S(56, 72, 3)], 7, 72, 0, 0, True, 16, {}, 71, 72, g.form)
    drops = [s for s in form.sections if s.kind == "drop"]
    assert [s.end - s.start for s in drops] == [24, 24]
    for s, chorus in zip(drops, (24, 56)):  # the riff alone for eight bars, then the whole chorus over the full drop
        assert not any(form.sung[s.start : s.start + 8]) and all(form.sung[s.start + 8 : s.end])
        assert form.order[s.start + 8 : s.end] == list(range(chorus, chorus + 16))


def test_everything_ducks_under_the_kick_in_a_big_drop(song40):
    mix, final, secs, _ = _build(song40, "edm")
    bars, drop = final.bars(), next(s for s in secs if s.kind == "drop")
    from scipy import signal
    crack = signal.sosfiltfilt(signal.butter(4, 2000, "highpass", fs=SR, output="sos"), mix.mean(0))
    b = bars[drop.start + 2]
    q = (b[1] - b[0]) / 4
    power = lambda k: np.mean([np.mean(crack[int((t + k * q) * SR) : int((t + (k + 1) * q) * SR)] ** 2) for t in (b[0], b[2])])  # noqa: E731 - beats without a clap
    assert power(0) > 0.7 * max(power(1), power(3))  # in 101 professional drops the sixteenths beside a kick lie 0.4 and 0.7 dB under it up there, no more
    eighth = drop.start + remix.PHRASE - 1
    assert -3 < _loud(mix, bars, eighth, eighth + 1) - _loud(mix, bars, eighth + 1, eighth + 2) < 0.5  # a fill on its last beat, not a hole: theirs loses 0.2 dB


def test_avicii_style_builds_a_whole_remix(song40):
    mix, final, secs, _ = _build(song40, "progressive_house")
    assert np.isfinite(mix).all() and [s.kind for s in secs].count("drop") == 2
    bars, drop, verse = final.bars(), next(s for s in secs if s.kind == "drop"), next(s for s in secs if s.kind == "verse")
    step = _loud(mix, bars, drop.start, drop.end) - _loud(mix, bars, verse.start, verse.end)
    assert 4 < step < 8  # a clear step up, not a leap: in 101 professional drops what comes before lies 2 dB under, and at most 4.5 in nine of ten


def test_a_song_is_only_taken_apart_once(tmp_path, monkeypatch):
    from djai import stems as st
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.1, (2, SR)).astype(np.float32)
    calls = []

    def neural(y, sr, say):
        calls.append("stems")
        return {k: (y * g).astype(np.float32) for k, g in zip(st.STEMS, (0.4, 0.3, 0.2, 0.1))}

    monkeypatch.setattr(st.settings, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(st.models, "runtime_available", lambda: True)
    monkeypatch.setattr(st, "_separate_neural", neural)
    monkeypatch.setattr(st, "_mdx", lambda x, *a, **k: calls.append("dry") or x * 0.25)

    def run():
        s = st.separate(y, SR)
        return s, st.dry_vocal(s["vocals"], SR)

    st._CACHE.clear(), st._DRY.clear()
    s1, d1 = run()
    st._CACHE.clear(), st._DRY.clear()  # as if the app had been closed
    s2, d2 = run()
    assert calls == ["stems", "dry"]
    assert all(np.array_equal(s1[k], s2[k]) for k in s1) and np.allclose(d1, d2, atol=1e-4)
    next((tmp_path / "stems").glob("*.drums.flac")).write_bytes(b"broken")  # a damaged file is simply redone
    st._CACHE.clear(), st._DRY.clear()
    run()
    assert calls == ["stems", "dry", "stems"]
    monkeypatch.setattr(st, "KEPT", 2)
    y = y[:, ::-1].copy()
    run()
    assert len({p.name.split(".")[0] for p in (tmp_path / "stems").iterdir()}) == 2
    st._CACHE.clear(), st._DRY.clear()


def _covers(cuts, lines):
    """Every line is heard whole or not at all."""
    return all(min(b, q) - max(a, p) < 0.1 or (a <= p + 0.08 and b >= q - 0.08) for a, b, _ in cuts for p, q in lines)


def test_joins_never_chop_a_line():
    bar = 2.0
    # a new line starts in the last bar: it is left for later rather than cut in half
    lines = [(0.5, 9.0), (12.6, 17.5)]
    cuts = remix.cut_points([(100.0, 0.0, 14.0)], lines, bar, 300.0)
    assert not cuts[0][2] and 9.0 <= cuts[0][1] < 12.6
    # a long note that runs over the end is finished
    cuts = remix.cut_points([(100.0, 0.0, 16.0)], [(8.2, 17.0)], bar, 300.0)
    assert cuts[0][1] >= 17.0
    # coming in: a pick-up is caught, the tail of someone else's line is skipped
    assert remix.cut_points([(100.0, 10.0, 8.0)], [(9.0, 17.0)], bar, 300.0)[0][0] <= 9.0
    assert 10.8 <= remix.cut_points([(100.0, 10.0, 8.0)], [(3.0, 10.8), (11.5, 17.0)], bar, 300.0)[0][0] <= 11.5


def test_joins_between_two_sung_stretches_do_not_overlap():
    lines = [(0.2, 5.0), (6.5, 9.0), (19.4, 27.0), (30.0, 33.0)]
    runs = [(50.0, 0.0, 8.0), (58.0, 20.0, 8.0), (66.0, 30.0, 4.0)]
    cuts = remix.cut_points(runs, lines, 2.0, 300.0)
    played = [(a + at - s, b + at - s) for (at, s, _), (a, b, _) in zip(runs, cuts)]
    assert all(e <= s + 0.02 for (_, e), (s, _) in zip(played, played[1:]))
    assert not any(bad for _, _, bad in cuts) and _covers(cuts, lines)


def test_a_line_too_long_to_wait_for_is_cut_between_words():
    cuts = remix.cut_points([(100.0, 20.0, 8.0)], [(2.0, 60.0)], 2.0, 300.0, [(19.6, 0.1), (20.1, 0.75), (23.0, 0.1), (27.5, 0.2), (28.1, 0.7), (33.0, 0.0)])
    assert cuts == [(19.6, 27.5, False)]


def test_random_joins_stay_in_bounds():
    rng, chopped = np.random.default_rng(0), []
    for _ in range(300):
        t, lines = 0.0, []
        while t < 80:
            p = t + rng.uniform(0.25, 2.5)
            t = p + rng.uniform(0.3, 6.0)
            lines.append((p, t))
        at, runs = 10.0, []
        for _ in range(5):
            size = 2.0 * rng.integers(1, 9)
            runs.append((at, 2.0 * rng.integers(0, 30), size))
            at += size + 2.0 * rng.integers(0, 3)
        cuts = remix.cut_points(runs, lines, 2.0, at + 10)
        played = [(a + w - s, b + w - s) for (w, s, _), (a, b, _) in zip(runs, cuts) if b > a]
        assert all(e <= s + 0.06 for (_, e), (s, _) in zip(played, played[1:]))
        assert all(_covers([c], lines) for c in cuts if not c[2])
        chopped += [c[2] for c in cuts]
    assert np.mean(chopped) < 0.2  # with no gaps between words given, only lines too long for any other way


def test_drop_ends_on_a_hit():
    secs = [remix.Section(0, 8, 2, True, "build"), remix.Section(8, 24, 3, kind="drop"), remix.Section(24, 32, 1, kind="intro")]
    parts = remix._club_parts(genres.get("edm").layers, secs, [], "anthem")
    at = lambda b: {l.sound for l in parts if b in l.bars}  # noqa: E731
    assert {"clubkick", "bass"} <= at(23) and {"impact", "crash", "sub", "supersaw"} <= at(24) and "clubkick" not in at(24)


def _choruses(parts, hook=None, told=()):
    """Eight bars per part, sung to the tune of that number (None: not sung), over a band at one level."""
    sr, bar = 22050, 2.0
    t = np.arange(int(bar / 8 * sr)) / sr
    rng = np.random.default_rng(3)

    def sing(seed, bars=8):
        notes = np.random.default_rng(seed).integers(50, 75, bars * 8)
        tone = lambda m: sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * h * t) / h for h in (1, 2, 3)) * np.exp(-3 * t)  # noqa: E731
        return np.concatenate([tone(m) for m in notes])

    voice = np.concatenate([np.zeros(int(bar * 8 * sr)) if p is None else sing(p) for p in parts]) * 0.2
    n = len(voice)
    band = 0.1 * rng.standard_normal(n)
    stems = {k: np.stack([x, x]).astype(np.float32) for k, x in (("vocals", voice), ("drums", band), ("bass", 0.2 * band), ("other", band))}
    beats = np.arange(64 * 4 + 1) * bar / 4
    a = Analysis(bpm=120.0, beats=beats, downbeat=0, key_root=0, mode="major", chords=[Chord(0, "maj")] * 64, duration=n / sr)
    sections, first, bars = remix.plan_sections(stems, sr, a, True)
    return sections, remix.find_choruses(stems, sr, a, bars, first, sections, hook, told)


def test_chorus_is_the_part_that_comes_back_not_the_loud_part():
    # intro, verse, verse, CHORUS, verse, verse, CHORUS, outro: only the tune says which part is the chorus
    sections, found = _choruses([None, 1, 2, 9, 3, 4, 9, 5])
    assert [lo for lo, _ in found] == [24, 48]
    marked = remix.mark_choruses(sections, found)
    assert all((s.level == 3) == any(lo <= s.start < hi for lo, hi in found) for s in marked)
    assert marked[0].start == sections[0].start and all(x.end == y.start for x, y in zip(marked, marked[1:]))


def test_the_words_tell_a_chorus_from_a_verse_that_also_comes_back():
    parts = [None, 1, 9, 2, 3, 1, 9, 5]  # the verse before the chorus returns note for note as well
    hook = np.zeros(64)
    hook[16:24] = hook[48:56] = 1.0
    assert [lo for lo, _ in _choruses(parts, hook)[1]] == [16, 48]


def test_the_user_knows_best_where_the_chorus_is():
    parts = [None, 1, 9, 2, 3, 1, 9, 5]
    starts = lambda told: [lo for lo, _ in _choruses(parts, told=told)[1]]  # noqa: E731
    assert starts([26, 50]) == [26, 50] and starts([50, 26]) == [26, 50]  # to the bar, even where nothing repeats
    assert starts([16]) == [16, 48] and starts([40]) == [8, 40]  # one is enough: the other is where the same thing comes back
    assert starts([500])[-1] <= 56 and starts([24, 25])[0] in (24, 0)  # beyond the end, and the same place twice
    alone = [None, None, None, 9, 8, None, None, None]  # one stretch of singing, so nothing comes back
    assert _choruses(alone)[1] == [] and [lo for lo, _ in _choruses(alone, told=[24])[1]] == [24]


def test_a_short_chorus_still_gets_a_full_build():
    S = remix.Section
    secs = [S(0, 8, 0), S(8, 32, 2), S(32, 40, 3), S(40, 64, 2), S(64, 72, 3), S(72, 80, 1)]
    form = remix.make_form(secs, 8, 80, 0, 0, True, 16, {}, 79, 80, "anthem")
    assert [s.kind for s in form.sections][:5] == ["intro", "verse", "lift", "build", "drop"]
    build = [s for s in form.sections if s.kind == "build"]
    assert [form.order[s.start] for s in build] == [32, 64] and all(s.end - s.start == 8 for s in build)


def test_the_drop_does_not_keep_people_waiting():
    S = remix.Section
    secs = [S(0, 20, 0), S(20, 41, 2), S(41, 49, 3), S(49, 81, 2), S(81, 89, 3), S(89, 97, 1)]
    voiced = set(range(20, 49)) | set(range(63, 97))  # ten bars of guitar solo after the first chorus
    form = remix.make_form(secs, 20, 97, 0, 0, True, 16, {}, 96, 97, "anthem", set(range(0, 97)), voiced)
    first, second = [s for s in form.sections if s.kind == "drop"]
    assert first.start <= 8 + 3 + 24 + 16
    verse = [s for s in form.sections if s.kind == "verse"][1]
    assert form.order[verse.start] in voiced or form.order[verse.start + 3] in voiced
    assert (verse.end - verse.start) % 4 == 0 and form.order[0] >= 12  # the last eight bars of the long intro
    easy = remix.make_form(secs, 20, 97, 0, 0, True, 16, {}, 96, 97, "tropical", set(range(0, 97)), voiced)
    assert all(s.end - s.start <= 16 for s in easy.sections if s.kind == "verse")
    assert easy.order[7] == easy.order[8] - 1 and easy.sung[7]  # the pick-up into her first line


def test_verse_is_where_the_singing_is():
    S = remix.Section
    secs = [S(0, 48, 2), S(48, 56, 3), S(56, 80, 2), S(80, 88, 3), S(88, 96, 1)]
    voiced = set(range(0, 24)) | set(range(40, 96))  # sixteen bars of solo right before the chorus's lift
    form = remix.make_form(secs, 0, 96, 0, 0, True, 16, {52: 52, 48: 52}, 95, 96, "anthem", set(), voiced)
    verse = next(s for s in form.sections if s.kind == "verse")
    assert np.mean([form.order[b] in voiced for b in range(verse.start, verse.end)]) > 0.9
    assert form.sections[0].kind == "intro" and form.sections[0].end == 4  # it starts with a voice, so four bars of beat first
    drop = [s for s in form.sections if s.kind == "drop"][0]
    assert len(set(form.order[drop.start + 8 : drop.end])) == 8  # the whole chorus, not its last four bars twice


def test_the_steady_grid_remembers_where_half_time_bars_start():
    a = Analysis(bpm=200.0, beats=np.arange(60) * 0.3, downbeat=0, key_root=0, mode="major", duration=17.0, pair=1)
    stems = {k: np.zeros((2, int(17 * SR)), dtype=np.float32) for k in ("vocals", "other")}
    assert remix.warp_stems(stems, SR, a, 1.1, 0)[1].pair == 1


def test_every_dance_style_drops_on_its_own_sounds():
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, kind="lift"), S(16, 24, 2, True, kind="build"), S(24, 40, 3, kind="drop"), S(40, 56, 3, kind="drop"), S(56, 58, 1, kind="ring")]
    heard = {}
    for name in remix.DROPS:
        g = genres.get(name)
        assert g.category == "Electronic"
        parts = remix._club_parts(g.layers, secs, [], g.form, genre=name)
        first, later = ({(l.sound, l.pattern) for l in parts if b in l.bars} for b in (26, 34))
        assert not [l.name for l in parts if remix.role(l.sound) == "bass" and set(l.bars) & set(range(16, 24))]  # gone in the build, so that it can come back
        assert first < later or later - first  # the second half brings something new
        heard[name] = frozenset(first)
    assert len(set(heard.values())) == len(heard)
    assert not any(s == "supersaw" for n in ("house", "tech_house", "techno", "ukgarage", "jersey_club", "dnb", "chiptune") for s, _ in heard[n])


def test_no_two_dance_styles_share_a_drop():
    looks = {n: (d.body, d.rhythms, tuple(x[0] for x in d.lead), d.riff) for n, d in remix.DROPS.items()}
    assert len(set(looks.values())) == len(looks)
    assert len({d.lead[0][0] for d in remix.DROPS.values()}) >= 8  # who plays the tune
    for n, d in remix.DROPS.items():
        assert all(len(r) == 16 for r in (*d.rhythms, d.riff or "." * 16)) and len(d.says) == 4 and "x" in d.says, n
        f = remix.FLOWS.get(n, remix.Flow())
        assert f.riff % 8 == f.first % 8 == f.last % 8 == 0 and f.first >= f.riff + 8 and f.last >= f.first and f.build in (4, 8), n
    speeds = [round(116 * np.prod(choose_rate(116, *genres.get(n).bpm_range))) for n in ("tropical_house", "house", "progressive_house", "edm", "techno", "trance", "hardstyle")]
    assert all(b - a >= 3 for a, b in zip(speeds, speeds[1:])), speeds


def test_every_style_has_its_own_running_order():
    S = remix.Section
    plan = [S(0, 8, 0), S(8, 24, 2), S(24, 40, 3), S(40, 56, 2), S(56, 72, 3)]
    def flow(name):
        f = remix.FLOWS.get(name, remix.Flow())
        form = remix.make_form(plan, 7, 72, 0, 0, True, 16, {}, 71, 72, "festival", flow=f)
        for s in (s for s in form.sections if s.kind == "drop"):
            assert not any(form.sung[s.start : s.start + f.riff]) and form.sung[s.start + f.riff]
            heard = [b for b, yes in zip(form.order[s.start : s.end], form.sung[s.start : s.end]) if yes]
            assert max(heard.count(b) for b in heard) <= 2 and len(set(heard)) == 16  # all of the chorus, and no line round and round
            assert (s.end - s.start) % 8 == 0
        return tuple((s.kind, s.end - s.start) for s in form.sections)
    assert ("build", 4) in flow("house") and ("build", 8) in flow("trance")
    assert len({flow(n) for n in ("house", "techno", "edm", "dnb", "dubstep", "synthwave")}) == 6
    secs = [S(0, 8, 1, kind="verse"), S(8, 20, 2, kind="lift"), S(20, 24, 2, True, kind="build"), S(24, 40, 3, kind="drop"), S(40, 42, 1, kind="ring")]
    kicks = lambda n: {b for l in remix._club_parts(genres.get(n).layers, secs, [], "festival", genre=n) if l.sound in remix.KICKS for b in l.bars if b < 24}  # noqa: E731
    assert kicks("house") == set(range(4, 20)) and not kicks("trance")  # house rolls on under her; trance waits


def test_the_last_drop_of_a_bass_style_is_not_a_copy():
    S = remix.Section
    secs = [S(0, 8, 2, True, kind="build"), S(8, 24, 3, kind="drop"), S(24, 32, 2, True, kind="build"), S(32, 48, 3, kind="drop")]
    parts = remix._club_parts(genres.get("dubstep").layers, secs, [], "festival", genre="dubstep")
    at = lambda b: {l.pattern for l in parts if l.sound == "wobble" and b in l.bars}  # noqa: E731
    assert at(9) == at(8) and at(33) != at(9) and at(33)


def test_a_shaker_on_its_own_is_not_as_loud_as_a_drum_kit():
    held = lambda *sounds: remix._seasoning([remix.Layer(x, "x...............") for x in sounds])  # noqa: E731
    assert held("shaker", "strum") == 10 and held("conga", "shaker") == 3
    assert held("kick", "snare", "shaker") == held("snare", "crash") == 0


def test_styles_without_a_drum_kit_get_no_drum_fills():
    S = remix.Section
    secs = [S(0, 8, 1), S(8, 24, 2), S(24, 32, 3)]
    sounds = lambda name: {l.sound for l in remix.arrange(genres.get(name).layers, secs, False, False, set())}  # noqa: E731
    assert "snareroll" in sounds("rock") and not {"snareroll", "crash"} & (sounds("acoustic") | sounds("celtic"))


def test_styles_differ_before_the_drop_too():
    S = remix.Section
    secs = [S(0, 16, 1, kind="verse"), S(16, 24, 2, kind="lift"), S(24, 32, 2, True, kind="build"), S(32, 56, 3, kind="drop"), S(56, 58, 1, kind="ring")]
    for bar in (12, 20, 28):  # late verse, lift, build
        seen = {}
        for name in remix.DROPS:
            g = genres.get(name)
            parts = remix._club_parts(g.layers, secs, [], g.form, genre=name)
            seen[name] = frozenset((l.sound, l.pattern, l.octave) for l in parts if bar in l.bars and remix.role(l.sound) == "music")
            assert seen[name], (name, bar)  # she is never left without a chord or a tune
        assert len(set(seen.values())) == len(seen), bar
    assert set(remix.SCENES) | {"country_edm", "progressive_house"} == set(remix.DROPS)


def test_a_drop_is_never_wider_than_a_club_record():
    from djai import effects as fx
    rng = np.random.default_rng(1)
    ratio = lambda y: 10 * np.log10(np.mean((y[0] - y[1]) ** 2) / np.mean((y[0] + y[1]) ** 2))  # noqa: E731
    wide = fx.bandpass(rng.normal(0, 0.1, (2, 2 * SR)).astype(np.float32), SR, 500, 4000)
    assert ratio(wide) > -1 and abs(ratio(fx.club_width(wide, SR, wide)) + 4) < 0.3
    narrow = fx.stereo_width(wide, 0.4)
    assert fx.club_width(narrow, SR, narrow) is narrow  # nothing to do, nothing done
    np.testing.assert_allclose(fx.club_width(wide, SR, wide).mean(0), wide.mean(0), atol=1e-6)  # the middle stays


MAJ = lambda *names: [Chord({"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9}[n[0]], "min" if n.endswith("m") else "maj") for n in names]  # noqa: E731


def test_drop_chords_suit_the_style_and_the_singer():
    song = MAJ("F", "G", "Am", "C") * 4
    house = [[(0, 16, 57)]] * 16  # she holds an A, at home in every chord below but G and Em
    got, new = remix.drop_chords(song, house, remix.DROPS["techno"], 0, "major")
    assert new and len({c.root for c in got}) == 1  # techno sits on one chord
    got, new = remix.drop_chords(song, [[]] * 16, remix.DROPS["trance"], 0, "major")
    assert not new and got == song  # nothing sung rubs against the song's own chords: they stay, in every style
    rubbing = [[(0, 16, {"F": 64, "G": 60, "A": 65, "C": 65}[c.name[0]])] for c in song]  # all a semitone off
    assert remix.drop_chords(song, rubbing, remix.DROPS["trance"], 0, "major")[1]
    kept, new = remix.drop_chords(song, house, remix.DROPS["edm"], 0, "major")
    assert not new and kept == song  # Gervais kept the song's chords, and so does EDM
    assert {c.seventh for c in remix.drop_chords(song, [[]] * 16, remix.DROPS["house"], 0, "major")[0]} == {10, 11}


def test_new_chords_never_rub_against_what_is_sung():
    song = MAJ("F", "G", "Am", "C") * 4
    tones = {"F": 65, "G": 67, "A": 69, "C": 72}
    sung = [[(0, 16, tones[c.name[0]])] for c in song]  # she sings every root
    for name, drop in remix.DROPS.items():
        got, new = remix.drop_chords(song, sung, drop, 0, "major")
        assert remix._rub(got, sung) <= remix._rub(remix.own_loop(song), sung) + 0.08, name
    odd = [Chord(1, "maj"), Chord(6, "min")] * 8  # nothing like the key it was given: leave it alone
    assert not remix.drop_chords(odd, [[]] * 16, remix.DROPS["trance"], 0, "major")[1]


def test_a_bar_can_have_two_chords():
    """We Got History goes A minor to G inside the bar; with one chord a bar the first drop was "not aligned with the song"."""
    two = Chord(9, "min", then=Chord(7, "maj"))
    assert two.name == "Am/G" and two.at(0.25).name[:2] == "Am" and two.at(0.5).name == "G"
    assert two.transposed(2).name == "Bm/A" and remix.own_loop([two, Chord(5, "maj")] * 8) == [two, Chord(5, "maj")] * 8
    assert remix._rub([two], [[(0, 8, 60), (8, 8, 62)]]) == 0 < remix._rub([Chord(9, "min")], [[(0, 8, 60), (8, 8, 68)]])
    line = remix.riff_line([[(0, 8, 69), (8, 8, 71)]] * 4, 0, "major", [two] * 4, (0, 4, 8, 12))
    assert all(note % 12 in two.at(at / 16).triad for bar in line for at, _, note in bar)


def test_a_long_note_changes_with_the_chord_in_the_middle_of_a_bar():
    beats = np.arange(9) * 0.5
    a = Analysis(bpm=120.0, beats=beats, downbeat=0, key_root=0, mode="major", chords=[Chord(9, "min", then=Chord(7, "maj")), Chord(5, "maj")], duration=4.0)
    out = render_layers([Layer("sub", "X...............", notes="R", octave=3, length=15.5, follow_energy=False)], a, SR, 4 * SR)[0].mean(axis=0)
    def pitch(p, q):
        x = out[int(p * SR) : int(q * SR)]
        return np.fft.rfftfreq(8 * len(x), 1 / SR)[np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x))))]
    for (p, q), note in (((0.1, 0.9), 57), ((1.1, 1.9), 55), ((2.2, 3.8), 53)):
        assert abs(12 * np.log2(pitch(p, q) / 440) + 69 - note) < 0.4, (p, note)


def _pushed(cut, early):
    """A song that goes Am/G | F/C, where the second chord of a bar comes in at `cut` and the first an eighth early or not."""
    chords = [Chord(9, "min", then=Chord(7, "maj"), cut=cut), Chord(5, "maj", then=Chord(0, "maj"), cut=cut)] * 8
    chords = look_ahead([replace(c, early=early) for c in chords])
    a = Analysis(bpm=100.0, beats=np.arange(65) * 0.6, downbeat=0, key_root=9, mode="minor", chords=chords, duration=38.4)
    play = lambda sound, notes, octave: render_layers([Layer(sound, "X.X.X.X.X.X.X.X.", notes=notes, octave=octave, length=1.9, follow_energy=False)], a, SR, int(38.4 * SR))[0]  # noqa: E731
    return a, librosa.resample(play("piano", "C", 4).mean(0), orig_sr=SR, target_sr=22050), librosa.resample(play("bass", "R", 1).mean(0), orig_sr=SR, target_sr=22050)


@pytest.mark.parametrize("cut, early", [(0.5, False), (0.375, False), (0.625, False), (0.5, True), (0.375, True)])
def test_chords_change_on_the_eighth_where_the_song_changes_them(cut, early):
    """We Got History is on G from the fourth eighth of the bar; a riff that waited for the fifth played A minor against it, once a bar."""
    a, music, bass = _pushed(cut, early)
    flat = [replace(c, cut=0.5, early=False, ahead=None) for c in a.chords]
    got = analysis._push(flat, music, bass, a.bars())
    assert {c.cut for c in got} == {cut} and all(c.early == early for c in got[1:])
    assert got == flat  # the same chords: only when they sound is another matter


def test_a_chord_that_comes_early_is_played_early():
    c, d = look_ahead([Chord(9, "min", then=Chord(7, "maj"), cut=0.375), Chord(5, "maj", early=True)])
    assert [c.at(i / 8).name for i in range(8)] == ["Am/G"] * 3 + ["G"] * 4 + ["F"]
    assert d.ahead is None and c.transposed(2).at(0.9).name == "G" and c.name == "Am/G"


def test_the_songs_own_band_plays_the_riff_in_the_drop():
    bars = [np.arange(5) * 0.5 + 2 * b for b in range(3)]
    parts = [Layer("supersaw", "X..X............", bars=[1], name="drop stab"), Layer("supersaw", "X.......X.......", bars=[1], name="drop stab's held chord")]
    curve = remix._chopped(parts, {1}, bars, 1000, 6000, 2.0, 0.5)
    at = lambda b, step: curve[int((2 * b + (step + 0.5) / 8) * 1000)]  # noqa: E731
    assert at(0, 5) == at(2, 5) == 1.0 and at(1, 0) == at(1, 3) == 2.0 and at(1, 6) == at(1, 12) == 1.0  # open on the riff's hits, half closed between


def test_one_chord_heard_wrongly_does_not_trip_the_loop():
    song = MAJ("F", "G", "Am", "C") * 4
    heard = list(song)
    heard[6] = Chord(4, "min")
    assert remix.own_loop(heard) == song


def test_the_last_drop_is_bigger_and_every_drop_grows():
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, True, kind="build"), S(16, 40, 3, kind="drop"), S(40, 48, 2, True, kind="build"),
            S(48, 72, 3, kind="drop"), S(72, 74, 1, kind="ring")]
    for name in remix.DROPS:
        g = genres.get(name)
        parts = remix._club_parts(g.layers, secs, [], g.form, genre=name)
        at = lambda b: {l.name for l in parts if l.bars and b in l.bars}  # noqa: E731
        tuned = lambda b: {l.sound for l in parts if l.bars and b in l.bars and remix.role(l.sound) == "music"}  # noqa: E731
        assert len(tuned(18)) <= (1 if name in remix.PARTY and name != "trance" else 2) and len(tuned(26)) <= 3 and len(tuned(50)) <= 3, (name, tuned(18), tuned(26), tuned(50))  # beat and bass, not an orchestra
        assert len(at(26)) > len(at(18)), name  # but something joins
        assert {n for n in at(58) if n.startswith("last drop's")} and not {n for n in at(18) if n.startswith("last drop's")}, name


def test_a_song_counted_twice_as_fast_as_anyone_would_is_halved():
    from djai.analysis import Analysis, retime
    a = Analysis(bpm=256.0, beats=np.arange(65) * 60 / 256, downbeat=0, key_root=0, mode="major", chords=MAJ("F", "F", "G", "G") * 4)
    b = retime(a, 1.0, 0, 0.5)
    assert b.bpm == 128 and [c.name for c in b.chords[:4]] == ["F", "G", "F", "G"]


def test_every_style_has_line_ups_that_differ_and_answer_back():
    from djai import casts
    from djai.instruments import VOICES
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, True, kind="build"), S(16, 40, 3, kind="drop"), S(40, 48, 2, True, kind="build"),
            S(48, 80, 3, kind="drop"), S(80, 82, 1, kind="ring")]
    assert set(casts.CASTS) == set(remix.DROPS)
    for name, some in casts.CASTS.items():
        g = genres.get(name)
        assert len({c.lead[0][0] for c in some}) == len(some), name  # nobody leads twice
        for i, c in enumerate(some):
            assert {x[0] for x in (*c.lead, *c.other, c.answer, c.drums, c.fill)} <= set(VOICES), (name, c.name)
            assert c.lead[0][0] != c.other[0][0], (name, c.name)
            parts = remix._club_parts(g.layers, secs, [], g.form, remix.Palette(cast=i), name)
            at = lambda b: {l.name for l in parts if l.bars and b in l.bars}  # noqa: E731
            told = [b for b in range(16, 39) if {n for n in at(b) if n.endswith("answer")}]
            assert remix.locks(remix.Palette().rhythm) and not told, (name, c.name)  # one riff, everybody on it
            if name in remix.PARTY:
                assert len({l.sound for l in parts if l.bars and 18 in l.bars and remix.role(l.sound) == "music"}) <= 1 + (name == "trance"), name  # trance: an arpeggio over long chords
                assert any(f"drop {c.drums[0]}" in n for n in at(25)) and not any(f"drop {c.drums[0]}" in n for n in at(17)), name
                assert "drop fill" in at(23), name
                continue
            loose = remix._club_parts(g.layers, secs, [], g.form, remix.Palette(cast=i, rhythm="X..X..X........."), name)
            told = {b for l in loose if l.name.endswith("answer") for b in l.bars or [] if b < 40}
            assert len(told) >= 2 and min(told) >= 24, (name, c.name)  # a sparse rhythm leaves room for a reply
            assert f"drop {c.drums[0]}" in at(25) and f"drop {c.drums[0]}" not in at(17) and f"drop {c.drums[0]}" in at(50), name
            assert at(23) & {"fill", "tom fill"}, name  # something rolls into the next eight


def test_a_song_gets_the_line_up_that_goes_with_it():
    from djai import casts
    for name, some in casts.CASTS.items():
        for i, c in enumerate(some):
            for family in c.suits:
                assert family in casts.CASTS[name][casts.pick(name, family, None, 7)].suits
        assert {casts.pick(name, None, None, 5, take) for take in range(3)} == set(range(len(some)))  # "another one" is another one
        assert casts.pick(name, None, None, 5) == casts.pick(name, None, None, 5)
    assert casts.cast_of("tropical_house", 0) is None


def test_the_drop_is_one_riff_that_keeps_going():
    chords = MAJ("Am") * 4
    phrase = [[(k, 2, 69 + (k * (b + 1)) % 7) for k in range(0, 16, 2)] for b in range(4)]
    for r in remix.RHYTHMS:
        hops = tuple(i for i, c in enumerate(r) if c != ".")
        a, b, c, turn = remix.riff_line(phrase, 9, "minor", chords, hops)
        assert a == b == c != turn and [x[0] for x in a] == list(hops)  # said three times, then a turn
        assert 2 <= len({x[2] for x in a}) <= 4  # a hook has few notes
    assert remix.riff_line([[]] * 4, 9, "minor", chords, (0, 8)) == [[]] * 4


def test_the_tune_never_stops_and_line_ups_differ():
    form = remix.Form(order=list(range(40)), sung=[False] * 40, sections=[remix.Section(0, 32, 3, kind="drop"), remix.Section(32, 40, 1, kind="ring")])
    a = Analysis(bpm=128, beats=np.arange(161) * 60 / 128, downbeat=0, key_root=9, mode="minor", chords=MAJ("Am") * 40)
    tune = {b: [(k, 2, 69 + k % 5) for k in range(0, 16, 2)] for b in range(40)}
    n = int(40 * 4 * 60 / 128 * 22050)
    x = remix.play_hook(form, tune, a, 22050, n, "anthem", remix.Palette(), "edm")
    bar = 4 * 60 / 128 * 22050
    half = lambda b, h: float(np.sqrt(np.mean(x[:, int((b + h / 2 + 0.05) * bar) : int((b + h / 2 + 0.5) * bar)] ** 2)))  # noqa: E731
    assert half(3, 1) > 0.5 * half(3, 0)
    assert half(2, 1) > 0.5 * half(2, 0)
    assert 0.5 < half(9, 0) / half(1, 0) < 2.0  # the next player is about as loud
    other = remix.play_hook(form, tune, a, 22050, n, "anthem", remix.Palette(cast=1), "edm")
    assert not np.allclose(x, other)


def test_words_come_through_however_busy_the_drop():
    from djai import effects as fx
    sr, rng = 22050, np.random.default_rng(3)
    bars = [np.linspace(b, b + 1, 5) for b in range(16)]
    n = 16 * sr
    noise = lambda g: (g * rng.standard_normal((2, n))).astype(np.float32)  # noqa: E731
    form = remix.Form(order=list(range(16)), sung=[b >= 8 for b in range(16)], sections=[remix.Section(0, 16, 3, kind="drop")])
    voice, buses = noise(0.1), {"music": noise(0.15), "hook": noise(0.1), "drums": noise(0.02)}
    before = {r: b.copy() for r, b in buses.items()}
    over = lambda: [remix._db(fx.lowpass(fx.highpass(x, sr, 1000), sr, 4000)[:, 10 * sr : 14 * sr]) for x in (voice, sum(buses.values()))]  # noqa: E731
    was = np.subtract(*over())
    remix._clear_the_words(buses, voice, noise(0.01), np.ones(n // 220 + 1), form, form.sections, bars, sr, n)
    assert was < -4 and np.subtract(*over()) > was + 3
    assert np.allclose(buses["hook"][:, : 7 * sr], before["hook"][:, : 7 * sr], atol=1e-4)  # nobody sings yet: nothing changes
    assert np.array_equal(buses["drums"], before["drums"])


def test_slow_tropical_gets_to_the_drop_in_a_minute_and_the_last_one_is_sung():
    S = remix.Section
    secs = [S(0, 8, 1), S(8, 32, 2), S(32, 48, 3), S(48, 72, 2), S(72, 88, 3)]
    make = lambda slow: remix.make_form(secs, 8, 88, 0, 0, True, 16, {}, 87, 90, "tropical", set(range(0, 88)), set(range(8, 88)), slow=slow)  # noqa: E731
    first = [next(s.start for s in make(x).sections if s.kind == "drop") for x in (True, False)]
    assert first[0] <= 21 and first[1] >= 32  # 80 bars a minute is three seconds each
    form = make(True)
    drops = [s for s in form.sections if s.kind == "drop"]
    assert not any(form.sung[drops[0].start : drops[0].end])
    assert form.sung[drops[1].start : drops[1].end] == [False] * 8 + [True] * 8  # Kygo's last drops carry her whole chorus
    tail = form.order[drops[1].start + 8 : drops[1].end]
    assert tail == list(range(tail[0], tail[0] + 8))


def test_loudness_runs_in_one_line_without_leaps_or_holes():
    sr, S = 22050, remix.Section
    secs = [S(0, 8, 1, kind="intro"), S(8, 16, 1, kind="verse"), S(16, 24, 2, kind="lift"), S(24, 32, 2, True, "build"), S(32, 48, 3, kind="drop"),
            S(48, 52, 1, kind="intro"), S(52, 60, 1, kind="verse")]
    bars = [np.linspace(b, b + 1, 5) for b in range(60)]
    level = np.array([-19] * 7 + [-5] + [-11] * 8 + [-5] * 8 + [-3] * 7 + [-6] + [-2] * 8 + [0] * 8 + [-8, -20, -19, -10] + [-11] * 8, dtype=float)
    x = np.random.default_rng(1).standard_normal((2, 60 * sr)).astype(np.float32) * np.repeat(10 ** (level / 20) * 0.1, sr).astype(np.float32)
    got = remix.loudness_of_bars(remix._flow(x, secs, bars, sr, remix.PATH), sr, bars)
    got -= np.median(got[32:48])
    step = np.abs(np.diff(got))
    assert step.max() < 6.5 and np.sort(step)[-4] < 4  # only the drop itself is a real step
    assert got[:8].max() - got[:8].min() < 6 and got[48:52].min() > -9.5  # the singer's pick-up no longer jumps out; no hole after the drop
    assert got[:32].min() > -14 and got[8:31].max() < -1


def test_a_line_up_is_made_to_fit_the_song():
    from djai import casts
    from djai.casts import CASTS, FAMILY, Song, leans, tailor
    straight, loose = tuple([1, .1, .3, .1] * 4), tuple([1, .2, .3, 1, .2, .2, 1, .2] * 2)
    for name, some in CASTS.items():
        d = remix.DROPS[name]
        home = {d.body[0], d.last[0], *(x[0] for x in (*d.lead, *d.more))}
        native = {FAMILY[x] for x in home if x in FAMILY}
        for c in some:
            for heard in ((), (("electric guitar", 0.4),), (("brass", 0.3), ("strings", 0.2))):
                song = Song(heard, 0.6, 0.4, loose)
                made, guest = tailor(c, song, name, home, d.rhythms[0])
                there = {FAMILY[x] for x in (*(y[0] for y in (*made.lead, *made.other)), made.answer[0]) if x in FAMILY}
                foreign = {f for f in there - native if not song.plays(f)}
                assert len(foreign) <= 1, (name, c.name, foreign)  # one guest, no zoo
                assert made.lead[0][0] != made.other[0][0]
            beat = [float(x != ".") for x in d.rhythms[0]]
            assert leans(tailor(c, Song((), 0.5, 0.5, loose), name, home, d.rhythms[0])[0].drums[1], loose, beat) >= leans(c.drums[1], loose, beat)
    assert Song(groove=loose).loose and not Song(groove=straight).loose
    a, b = (casts.pick("edm", None, None, 0, 0, Song(((x, 0.4),), 0.6, 0.4, straight)) for x in ("brass", "strings"))
    assert "brass" in CASTS["edm"][a].suits and "strings" in CASTS["edm"][b].suits
    assert {casts.pick("edm", None, None, 0, t, Song((), 0.6, 0.4, straight)) for t in range(3)} == {0, 1, 2}


def test_a_pick_up_belongs_to_the_bar_it_leads_into():
    """"You're HOT", sung just before the bar line, starts the chorus on the next bar; or the drop lands on "you're up"."""
    from djai import words
    bars = [np.arange(5) * 0.5 + 2.0 * i for i in range(24)]
    text = "you're hot then you're cold you're yes then you're no".split()
    sung = [(first - 0.6 + 0.35 * i, first - 0.3 + 0.35 * i, w) for first in (8.0, 32.0) for i, w in enumerate(text)]
    sung += [(20.0 + 0.5 * i, 20.3 + 0.5 * i, w) for i, w in enumerate("nobody ever sings these other ones again".split())]
    hook = words.hook(sorted(sung), bars)
    assert hook[4] > 0 and hook[16] > 0 and hook[3] == 0 and hook[15] == 0


def test_the_last_line_before_a_drop_is_never_thrown_away():
    """"You're up, then you're down", held a little past the bar line, with her chorus coming in on the drop."""
    runs = [(100.0, 20.0, 16.0), (116.0, 20.0, 16.0)]  # the build, then the chorus again from its pick-up
    lines = [(19.6, 25.0), (26.0, 33.0), (33.8, 36.4)]
    (_, end, _), (again, _, _) = remix.cut_points(runs, lines, 2.0, 300.0)
    assert end >= 35.4  # down to the held end of the last word
    assert end + 80.0 <= again + 96.0 + 0.02  # and not into the next stretch
    # the same without a breath anywhere: the last dip is just before "down"
    (_, end, _), _ = remix.cut_points(runs, [(10.0, 60.0)], 2.0, 300.0, [(30.0, 0.2), (33.0, 0.2), (34.7, 0.1)])
    assert end >= 35.9


def test_a_drop_is_a_beat_one_bass_one_stab_and_the_singer():
    S = remix.Section
    secs = [S(0, 8, 1, kind="verse"), S(8, 16, 2, True, kind="build"), S(16, 40, 3, kind="drop"), S(40, 48, 2, True, kind="build"),
            S(48, 72, 3, kind="drop"), S(72, 74, 1, kind="ring")]
    for name in remix.PARTY:
        g = genres.get(name)
        parts = remix._club_parts(g.layers, secs, [], g.form, genre=name)
        at = lambda b, r: {l.sound for l in parts if l.bars and b in l.bars and remix.role(l.sound) == r}  # noqa: E731
        for b in (*range(16, 23), *range(24, 31)):
            assert len(at(b, "bass")) == 1 and len(at(b, "music")) == 1 + (name == "trance") and at(b, "drums") & set(remix.KICKS), (name, b)
        what = lambda b: {(l.sound, l.pattern) for l in parts if b in l.bars and remix.role(l.sound) != "drums"}  # noqa: E731
        assert what(16) != what(19) and what(16) == what(18) and what(16) == what(20), name  # said three times, answered in the fourth bar, and again
        mine = remix._club_parts(g.layers, secs, [], g.form, remix.Palette(main="banjo", front=True), name)
        assert {l.sound for l in mine if 18 in l.bars and remix.role(l.sound) == "music"} == {"strum"}, name  # the one you asked for by name
    looks = [(p.kick, p.clap, p.bass, p.top) for p in remix.PARTY.values()]
    assert len(set(looks)) == len(looks)


def test_new_drums_and_bass_can_be_heard_on_their_own():
    from djai.instruments import render_note
    level = lambda x, *f: float(np.sqrt(np.mean(render_note(x, SR, f, 0.15) ** 2)))  # noqa: E731
    assert level("bigclap") > 1.5 * level("clap")
    kick = render_note("partykick", SR, (), 0.2).mean(0)
    assert np.abs(kick[: SR // 100]).max() > 0.3 and np.isfinite(kick).all() and level("donk", 55.0) > 0.1


def test_the_first_hit_of_a_drop_opens_wide_and_keeps_its_bass(song40):
    mix, final, secs, _ = _build(song40, "edm")
    from scipy import signal
    bars, drop = final.bars(), next(s for s in secs if s.kind == "drop")
    spans = [(int(bars[s.start][0] * SR), int(bars[s.end - 1][-1] * SR)) for s in secs if s.kind == "drop"]
    done = fx.club_master(mix, SR, spans).mean(0)
    top = signal.sosfiltfilt(signal.butter(4, 2500, "highpass", fs=SR, output="sos"), done)
    low = signal.sosfiltfilt(signal.butter(4, 120, fs=SR, output="sos"), done)
    beat = lambda x, b: float(np.sqrt(np.mean(x[int(bars[b][0] * SR) : int(bars[b][1] * SR)] ** 2)))  # noqa: E731
    later = [drop.start + k for k in (1, 2, 4, 5)]
    assert beat(top, drop.start) > 1.1 * np.median([beat(top, b) for b in later])
    assert beat(low, drop.start) > 0.8 * np.median([beat(low, b) for b in later])


def _plan(**kw):
    S = remix.Section
    song = [S(0, 4, 0), S(4, 24, 2), S(24, 36, 3), S(36, 56, 2), S(56, 72, 3), S(72, 100, 2)]
    form = remix.make_form(song, 4, 100, 0, 0, True, 16, {}, 99, 100, "festival", voiced=set(range(4, 36)) | set(range(52, 100)), flow=remix.FLOWS["edm"], **kw)
    return form, [(s.kind, form.order[s.start : s.end], form.sung[s.start : s.end]) for s in form.sections]


def test_a_song_with_a_drop_of_its_own_keeps_it():
    form, secs = _plan(plan="own drop", chants=[(35, 51), (90, 106)])  # as Clarity: chorus, then a crowd without words, then the chorus again
    drops = [x for x in secs if x[0] == "drop"]
    assert drops[0][1][:16] == list(range(36, 52)) and drops[0][1][16:24] == list(range(28, 36)) and all(drops[0][2][:24])
    assert drops[1][1][:16] == list(range(36, 52))  # the one that follows a chorus, not a later one over other singing
    assert len(form.own) == 32 and all(36 <= form.order[b] < 52 for b in form.own)
    kinds = [x[0] for x in secs]
    assert kinds[:5] == ["intro", "verse", "lift", "build", "drop"]
    assert secs[2][1] + secs[3][1] == list(range(24, 36))  # the whole chorus leads up to it, its last line lands on the drop


def test_a_country_song_runs_straight_into_its_chorus():
    form, secs = _plan(plan="straight in")
    kinds = [x[0] for x in secs]
    assert kinds[: kinds.index("drop") + 1] == ["intro", "verse", "build", "drop"]
    first = secs[kinds.index("drop")]
    assert first[1][:12] == list(range(24, 36)) and first[2] == [True] * 12 + [False] * 4  # twelve bars of chorus, four of riff
    assert secs[kinds.index("drop") + 1][0] == "verse" and form.sections[kinds.index("drop") + 1].level == 2  # the beat rolls on
    last = [x for x in secs if x[0] == "drop"][-1]
    assert last[1][:16] == list(range(56, 72))


def test_the_verse_after_a_straight_drop_carries_on_with_the_next_line():
    form = remix.Form([], [], [])
    flow = remix.FLOWS["edm"]
    remix._dance_round(form, 1, 33, 62, 78, 62, 1, False, flow, "straight in", [], {33, 37}, set(range(33, 78)), True)
    assert form.order[:8] == list(range(33, 41))  # 29 bars to the chorus: the odd one is not taken off the front, in the middle of a line


def test_a_chant_keeps_the_chords_it_was_written_over():
    secs = [remix.Section(0, 8, 1, kind="verse"), remix.Section(8, 16, 2, kind="build"), remix.Section(16, 40, 3, kind="drop")]
    g = genres.get("edm")
    chant = frozenset(range(16, 32))
    parts = remix._club_parts(g.layers, secs, [], g.form, remix.Palette(), "edm", 0, frozenset(), chant)
    tuned = [l for l in parts if remix.role(l.sound) in ("music", "bass") and l.sound not in ("riser", "uplifter", "impact")]
    assert not any(b in chant for l in tuned for b in l.bars or range(40))  # nothing of ours to clash with it
    assert any(32 <= b < 40 for l in tuned for b in l.bars or ())  # and the synths are back when the words are
    assert any(b in chant for l in parts if remix.role(l.sound) == "drums" for b in l.bars or ())  # the beat never left


def test_the_drops_bass_has_no_third_among_its_overtones():
    """The fifth overtone is a major third: under a minor chord it is a wrong note, and it was the loudest thing there."""
    from djai.instruments import render_note
    f = 43.65
    for sound in ("partybass", "snarl"):
        x = render_note(sound, SR, (f,), 0.5).mean(axis=0)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        at = lambda m: spec[int(round(f * m * len(x) / SR)) + np.arange(-2, 3)].max()  # noqa: E731, B023
        assert max(at(5), at(10)) < 0.05 * at(4)
    parts = remix.party([], [remix.Section(0, 16, 3, kind="drop")], remix.PARTY["edm"])
    assert {l.sound for l in parts if l.name.startswith("drop bass")} == {"partybass"}


def test_a_chorus_with_two_halves_keeps_both():
    c = {"G": Chord(7, "maj"), "C": Chord(0, "maj"), "F": Chord(5, "maj"), "Em": Chord(4, "min")}
    two = [c[x] for x in "G C G F G C G F Em F F C Em F F C Em F F C".split()]
    assert remix.own_loop(two) == two
    misheard = [c[x] for x in "G C G F G C Em F G C G F G C G F".split()]
    assert remix.own_loop(misheard) == [c[x] for x in "G C G F".split()] * 4  # one bar heard wrongly is still put right


def test_a_country_drop_is_led_by_synths_with_the_songs_own_guitars_behind():
    party = remix.PARTY["country_edm"]
    assert {x[0] for x in party.stabs} <= {"supersaw", "anthem"}  # a made-up slide guitar was heard as an electric piano
    assert party.band > remix.PARTY["edm"].band


def test_the_song_and_the_style_choose_the_plan():
    f = remix.FLOWS
    assert remix.choose_plan(f["edm"], [(36, 52)], "slide guitar") == "own drop"
    assert remix.choose_plan(f["edm"], [], "slide guitar") == "straight in"
    assert remix.choose_plan(f["edm"], [], "piano") == remix.choose_plan(f["edm"], [], None) == "sing-along"
    assert remix.choose_plan(f["tech_house"], [], "banjo") == "riff"
    assert set(remix.PLANS) == {"own drop", "straight in", "sing-along", "riff"}


def test_every_riff_is_a_whole_bar_with_hits_between_the_beats():
    assert set(remix.RIFFS) <= set(remix.PARTY)
    for name, some in remix.RIFFS.items():
        assert len(set(some)) == len(some) >= 4, name
        for r in some:
            on = [i for i, c in enumerate(r) if c != "."]
            assert len(r) == 16 and sum(i % 2 for i in on) >= 2 and len({r[i : i + 4] for i in range(0, 16, 4)}) > 1, (name, r)


def test_the_riff_has_a_top_line_louder_when_nobody_sings():
    S = remix.Section
    secs = [S(0, 8, 2, True, kind="build"), S(8, 24, 3, kind="drop"), S(24, 26, 1, kind="ring")]
    riff = remix.RIFFS["edm"][1]
    parts = remix._club_parts(genres.get("edm").layers, secs, [], "anthem", remix.Palette(riff=riff), "edm", 1, frozenset(range(16, 24)))
    loud = lambda b: max(l.gain_db for l in parts if "top line" in l.name and b in l.bars)  # noqa: E731
    assert all(loud(b) < loud(c) for b in range(8, 15) for c in range(16, 23))
    at = lambda b, name: {l.pattern for l in parts if l.name == name and b in l.bars}  # noqa: E731
    assert at(9, "drop stab") == {riff} and at(9, "drop bass") == {"X" + riff[1:]}  # the bass moves with it
    assert {l.length for l in parts if l.name == "drop bass"} == {0}  # and is held from hit to hit


def test_a_bass_that_is_held_has_no_holes():
    """In 101 drops the emptiest sixteenth of a beat is 6 dB under the fullest; ours was 27."""
    a = Analysis(bpm=120.0, beats=np.arange(9) * 0.5, downbeat=0, key_root=0, mode="major", chords=[Chord(0, "maj")] * 2, duration=4.0)
    line = lambda length: render_layers([Layer("partybass", "X..X..X...X..X..", notes="R", octave=1, length=length, follow_energy=False)], a, SR, 4 * SR)[0].mean(axis=0)  # noqa: E731
    step = lambda x: 10 * np.log10(np.array([np.mean(x[int(i * SR / 8) : int((i + 1) * SR / 8)] ** 2) for i in range(32)]) + 1e-12)  # noqa: E731
    assert np.ptp(step(line(0))) < 12 < np.ptp(step(line(1.0)))


def _looped(chords, tune=None, bars=16, order=None):
    S = remix.Section
    form = remix.Form(order or list(range(4 + bars)), [True] * (4 + bars), [S(0, 4, 2, True, kind="build"), S(4, 4 + bars, 3, kind="drop")])
    return form, remix.hold_loop(form, MAJ("C", "C", "C", "C") + chords, tune or {})


def test_the_drop_keeps_the_choruss_loop_when_the_song_leaves_it():
    """We Got History's chorus is a loop of two bars and then a tail. VAVO holds the loop under all of it."""
    form, (under, found) = _looped(MAJ("Am", "F") * 4 + MAJ("F", "Em", "F", "C") * 2)
    assert under[:4] == form.order[:4] and under[4:20] == [4, 5, 6, 7] * 4
    assert [found[b].name for b in range(4, 20)] == ["Am", "F"] * 8 and form.order[4:20] == list(range(4, 20))  # she goes on in the song's order


def test_a_loop_is_not_forced_on_a_song():
    form, (under, found) = _looped(MAJ("Am", "F", "C", "G") * 4)  # a loop already
    assert under == form.order and not found
    form, (under, found) = _looped(MAJ("Am", "F", "C", "G", "Dm", "E", "F", "C") * 2)  # no loop at all
    assert under == form.order and not found
    tune = {b: [(0, 16, 64 if b < 12 else 68)] for b in range(4, 20)}  # she holds a G sharp over the tail, and that is why it has an E
    form, (under, found) = _looped(MAJ("Am", "F") * 4 + [Chord(4, "maj")] * 8, tune)
    assert under == form.order and not found


def test_the_top_line_agrees_with_the_singer():
    chords = MAJ("C", "C")
    for note, voice in ((67, "G"), (64, "E")):
        line = remix.top_line("X..X..X...X..X..", chords, [[(0, 16, note)]] * 2, 3)
        sung = [round(12 * np.log2(remix._chord_freqs(chords[0], 5, x, 0)[0] / 440) + 69) % 12 == note % 12 for x in line]
        assert len(line) == 5 and np.mean(sung) >= 0.4 and len(set(line)) >= 2, (voice, line)  # her note most, in a line that still moves
    assert remix.top_line("X..X..X...X..X..", chords, [[], []], 3, (line,)) != line
    assert remix.top_line("X..X", chords, [[], []], 3) == remix.top_line("X..X", chords, [[], []], 3)


def test_bar_eight_keeps_going_up_to_its_last_beat():
    S = remix.Section
    parts = remix.party([], [S(0, 16, 3, kind="drop"), S(16, 17, 1, kind="ring")], remix.PARTY["edm"], riff=remix.RIFFS["edm"][0])
    hits = lambda b, name: sorted({i for l in parts if l.name.startswith(name) and b in l.bars for i, c in enumerate(l.pattern) if c in "xX"})  # noqa: E731
    assert hits(7, "drop kick") == [0, 4, 8] and max(hits(7, "drop stab")) >= 10 and max(hits(7, "drop bass")) >= 10


def test_a_crowd_without_words_is_found_and_a_singer_is_not():
    sr, bar = 22050, 2.0
    rng = np.random.default_rng(5)
    def sing(seed):  # sixteen notes of a bar, each with its own loudness
        r = np.random.default_rng(seed)
        t = np.arange(int(sr * bar / 16)) / sr
        return np.concatenate([r.uniform(0.02, 0.5) * sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)) for f in r.uniform(200, 900, 16)])
    bars = [np.arange(5) * bar / 4 + i * bar for i in range(48)]
    y = np.concatenate([sing(100 + i % 2 if 20 <= i < 36 else i) for i in range(48)])
    v = np.stack([y, y]).astype(np.float32) + rng.normal(0, 1e-4, (2, len(y))).astype(np.float32)
    words = [(i * bar + 0.4 * k, i * bar + 0.4 * k + 0.3, "la") for i in range(48) if not 20 <= i < 36 for k in range(4)]
    assert remix.find_chants(v, sr, bars, words) == [(20, 36)]
    assert remix.find_chants(v, sr, bars, []) == []  # no words to go by, nothing claimed
    assert remix.find_chants(v, sr, bars, [(i * bar + 0.4 * k, i * bar + 0.4 * k + 0.3, "la") for i in range(48) for k in range(4)]) == []


def test_what_comes_before_the_drop_is_as_full_as_the_singer(song40):
    """The listener's words: "it sounds like it's only vocals". The band and a bass are there from the verse on."""
    from scipy import signal
    mix, final, secs, _ = _build(song40, "edm")
    bars = final.bars()
    low = signal.sosfiltfilt(signal.butter(4, 120, fs=SR, output="sos"), mix.mean(0))
    deep = lambda p, q: 10 * np.log10(np.mean(low[int(bars[p][0] * SR) : int(bars[q - 1][-1] * SR)] ** 2) + 1e-12)  # noqa: E731
    build, drop = next((x, y) for x, y in zip(secs, secs[1:]) if y.kind == "drop")
    lift = next(s for s in secs if s.kind == "lift")
    inside = deep(drop.start, drop.start + 7)
    assert -20 < deep(lift.start, lift.end) - inside < -2  # a bass, but the drop's is another matter
    assert deep(build.start, build.end - 2) - inside > -20
    assert deep(build.end - 1, build.end) - inside < -14  # gone in the last bar, so that it can come back
