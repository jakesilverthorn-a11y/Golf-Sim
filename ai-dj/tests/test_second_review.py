"""Faults found by reading the code: each of these once went wrong without saying so."""

import os

import numpy as np
import pytest

from djai import analysis, audio, desktop, effects as fx, genres, models, palette, pipeline, settings
from djai.pipeline import TransformOptions, _mashup, analyse_once, choose_rate, transform
from djai.progress import Mistake
from djai.voice import VoiceOptions, follows_notes
from djai.web import create_app

SR = 44100


def test_a_little_faster_is_only_a_little_faster(song, monkeypatch):
    real = pipeline.analyse_once

    def slow_song(y, sr, say=None):  # the test song, counted so that EDM needs double time
        a = real(y, sr)
        return analysis.retime(a, 1.0, 0, 0.5)

    monkeypatch.setattr(pipeline, "analyse_once", slow_song)
    first = transform(song, SR, TransformOptions(genre="edm")).summary()
    for by in (0.97, 1.03):
        bpm = round(first["result"]["bpm"] * by)
        again = transform(song, SR, TransformOptions(genre="edm", bpm=bpm, beat=first["beat"])).summary()
        assert abs(again["tempo_rate"] / first["tempo_rate"] - by) < 0.02 and abs(again["result"]["bpm"] - bpm) < 0.2
    assert first["beat"] == choose_rate(first["original"]["bpm"], *genres.get("edm").bpm_range)[1] == 2


def test_too_little_song_and_missing_ai_parts_are_said_at_once(song, monkeypatch):
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    monkeypatch.setattr(pipeline, "analyse_once", lambda *a: 1 / 0)  # nothing slow may run first
    for o in (dict(start=30, end=10), dict(start=5000), dict(ai_backend="replicate", genre="edm"), dict(ai_backend="replicate")):
        with pytest.raises(Mistake):
            transform(song, SR, TransformOptions(**o))


def test_raised_parts_are_not_clipped_by_a_speed_change():
    if not fx._has_rubberband():
        pytest.skip("this ffmpeg has no stretcher")
    t = np.arange(2 * SR) / SR
    loud = 1.8 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    assert np.abs(fx.stretch_and_shift(np.stack([loud, loud]), SR, 1.1)).max() > 1.6


def test_the_singer_in_the_centre_speaker_is_kept():
    sound = np.zeros((6, 100), np.float32)
    sound[2] = 0.5  # 5.1: the centre
    y = audio.as_stereo(sound)
    assert y.shape == (2, 100) and np.allclose(y[0], y[1]) and y[0][0] > 0.3
    sound[2], sound[4] = 0, 0.5  # back left
    y = audio.as_stereo(sound)
    assert y[0][0] > 0.3 and y[1][0] == 0
    assert np.abs(audio.as_stereo(np.ones((6, 10), np.float32))).max() <= 1


def test_a_failed_download_is_not_remembered(song, monkeypatch):
    from djai import beats

    monkeypatch.setattr(models, "runtime_available", lambda: True)
    monkeypatch.setattr(beats, "track", lambda *a: 1 / 0)
    y = song[:, : 9 * SR]
    pipeline._ANALYSED.clear()
    assert analyse_once(y, SR).rough and not pipeline._ANALYSED
    monkeypatch.setattr(models, "runtime_available", lambda: False)  # nothing better to wait for
    assert not analyse_once(y, SR).rough and len(pipeline._ANALYSED) == 1


def test_voices_that_land_on_notes_get_a_song_that_is_in_tune(song, monkeypatch):
    assert follows_notes(VoiceOptions(preset="robot")) and follows_notes(VoiceOptions(autotune=0.5)) and follows_notes(VoiceOptions(harmony="third"))
    assert not follows_notes(VoiceOptions(preset="deeper")) and not follows_notes(VoiceOptions(harmony="octave_up"))
    monkeypatch.setattr(palette, "tuning", lambda *a: 30.0)
    asked = []
    real = fx.stretch_and_shift
    monkeypatch.setattr(fx, "stretch_and_shift", lambda y, sr, rate=1.0, semitones=0.0, **k: asked.append(semitones) or real(y, sr, rate, semitones, **k))
    y = song[:, : 8 * SR]
    transform(y, SR, TransformOptions(voice=VoiceOptions(autotune=1.0), separation="fast"))
    assert asked[:2] == [-0.3, -0.3]  # the band and the singer alike
    asked.clear()
    transform(y, SR, TransformOptions(voice=VoiceOptions(reverb=0.3), separation="fast"))
    assert not asked


def test_a_second_song_that_drifts_stays_on_the_beat(monkeypatch):
    def clicks(times, seconds):
        x = np.zeros(int(seconds * SR), np.float32)
        for t in times:
            i = int(t * SR)
            x[i : i + 400] += np.hanning(400)[: len(x[i : i + 400])]
        return np.stack([x, x])

    def told(beats, bpm):
        return analysis.Analysis(bpm=bpm, beats=beats, downbeat=0, key_root=0, mode="major", chords=[analysis.Chord(0, "maj")] * (len(beats) // 4), duration=beats[-1])

    k = np.arange(160)
    live = 0.3 + k * 0.5 + 1.2 * np.sin(k / 160 * np.pi)  # over a second off a steady count half way through
    steady = 0.5 + k * 0.48
    monkeypatch.setattr(pipeline, "analyze", lambda *a: told(live, 120.0))
    mix = np.full((2, int(76 * SR)), 0.1, np.float32)
    out = _mashup(clicks(live, 82), SR, told(steady, 125.0), TransformOptions(mashup_part="full"), mix, [], lambda m: None)
    e = np.abs(out[0])
    late = []
    for t in steady[4:150]:
        i = int(t * SR)
        w = e[i - 4000 : i + 4400]
        late.append((int(np.argmax(w)) - 4200) / SR)
    assert np.percentile(np.abs(late), 95) < 0.03


def test_saving_survives_a_missing_drive(tmp_path, monkeypatch):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "a.mp3").write_bytes(b"x")
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(settings, "default_output_dir", lambda: tmp_path / "Music")
    (tmp_path / "file").write_text("not a folder")
    monkeypatch.setattr(settings, "status", lambda: {"output_dir": str(tmp_path / "file" / "gone")})
    api, seen = desktop.Api(str(tmp_path / "work")), []
    monkeypatch.setattr(api, "_dialog", lambda kind, **k: seen.append(k["directory"]) or str(tmp_path / "Music" / "b.mp3"))
    assert os.path.isfile(api.save_result("a.mp3", "b.mp3")) and seen == [str(tmp_path / "Music")]
    assert not [n for n in vars(api) if not n.startswith("_")]  # the page can reach everything without an underscore


def test_other_websites_get_nothing(tmp_path):
    c = create_app(str(tmp_path)).test_client()
    ours = {"Host": "127.0.0.1:5000"}
    assert c.get("/", headers=ours).status_code == 200 and c.get("/", headers={"Host": "[::1]:5000"}).status_code == 200
    assert c.get("/api/settings", headers={**ours, "Origin": "http://127.0.0.1:5000"}).status_code == 200
    for bad in ({**ours, "Origin": "https://evil.example"}, {**ours, "Origin": "null"}, {"Host": "evil.example:5000"}):
        assert c.post("/api/presets", json={"presets": {}}, headers=bad).status_code == 403


def test_the_producers_vocal_level_reaches_the_slider():
    from djai.producer import RemixPlan, plan_to_params

    def plan(level):
        return plan_to_params(RemixPlan(**{
            "title": "t", "explanation": "e", "genre": "country", "custom_style": "", "drums_from": "none", "instruments_from": "none",
            "mode": "none", "intensity": 1, "bpm": None, "tempo": None, "pitch": 0, "varispeed": 0,
            "voice": {"preset": "natural", "pitch": 0, "autotune": 0, "harmony": "none", "double": False, "reverb": 0, "colour": "none", "level": level},
            "stems": {"vocals": None, "drums": None, "bass": None, "other": None}, "add": [], "effects": [], "builds": False, "intro_bars": 0, "outro_bars": 0}))

    assert plan(0)["stems"]["vocals"] == 0 and "vocals" not in plan(1)["stems"]


def test_choosing_demucs_is_not_answered_with_the_other_splitters_work(tmp_path, monkeypatch):
    from djai import stems

    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    y = np.random.default_rng(1).uniform(-0.3, 0.3, (2, SR)).astype(np.float32)
    parts = lambda k: {n: y * k for n in stems.STEMS}  # noqa: E731
    stems._CACHE.clear()
    monkeypatch.setattr(models, "runtime_available", lambda: True)
    monkeypatch.setattr(stems, "_separate_neural", lambda *a: parts(0.5))
    monkeypatch.setattr(stems, "_separate_demucs", lambda *a: parts(0.1))
    stems.separate(y, SR)  # as when the song is loaded
    assert np.allclose(stems.separate(y, SR, "demucs")["vocals"], 0.1 * y, atol=1e-3)
    stems._CACHE.clear()
    monkeypatch.setattr(stems, "_separate_neural", lambda *a: 1 / 0)
    assert np.allclose(stems.separate(y, SR)["vocals"], 0.5 * y, atol=1e-3)  # and the usual one is still remembered
