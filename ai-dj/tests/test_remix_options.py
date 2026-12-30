"""Remix types, voice changer, stems, genre mash-ups, effects, arrangement and the AI producer."""

from types import SimpleNamespace

import numpy as np
import pytest

from djai import effects as fx
from djai.genres import CATEGORY_ORDER, GENRES, by_category, fuse, get
from djai.instruments import DEFAULT_PARTS, VOICES, default_layer, role
from djai.pipeline import EFFECTS, MODES, TransformOptions, _key_distance, parse_effect, transform
from djai.stems import STEMS, separate
from djai.voice import PRESETS, VoiceOptions, autotune, harmonize, process, shift_curve, track_pitch

SR = 44100


def _tone(midi_notes, dur=0.5, sr=SR):
    """A voice-like tone (harmonics) singing the given MIDI notes."""
    out = []
    for m in midi_notes:
        f = 440 * 2 ** ((m - 69) / 12)
        t = np.arange(int(dur * sr)) / sr
        out.append(sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6)) * 0.2)
    y = np.concatenate(out).astype(np.float32)
    return np.stack([y, y])


def _pitch(y, sr=SR):
    import librosa

    f0, *_ = librosa.pyin(y[0], fmin=80, fmax=1000, sr=sr)
    return float(np.nanmedian(f0))


# ---------------------------------------------------------------- catalogue

def test_catalogue_is_big_and_consistent():
    assert len(GENRES) >= 40 and len(MODES) >= 15 and len(PRESETS) >= 20 and len(VOICES) >= 45 and len(EFFECTS) >= 20
    assert set(DEFAULT_PARTS) == set(VOICES)
    cats = by_category()
    assert list(cats) == [c for c in CATEGORY_ORDER if c in cats]
    assert sum(len(v) for v in cats.values()) == len(GENRES)
    for name in VOICES:
        default_layer(name)


def test_fuse_takes_drums_from_one_genre_and_instruments_from_another():
    g = fuse(get("country"), drums_from=get("trap"))
    sounds = [l.sound for l in g.layers]
    assert "banjo" in sounds and "kick808" in sounds
    assert not any(l.sound == "kick" for l in g.layers)  # country's own kick is replaced
    assert g.label == "Country + Trap" and g.bpm_range == get("trap").bpm_range
    assert all(role(l.sound) != "drums" for l in g.layers if l.sound in ("banjo", "strum", "upright"))


def test_key_distance_prefers_relative_keys_and_short_moves():
    assert _key_distance(0, "major", 9, "minor") == 0  # C major ~ A minor
    assert _key_distance(0, "major", 2, "major") == 2
    assert _key_distance(0, "major", 10, "major") == -2


def test_parse_effect():
    assert parse_effect("reverb") == ("reverb", 0.6)
    assert parse_effect("Phaser=0.25") == ("phaser", 0.25)
    assert parse_effect("echo=7") == ("echo", 1.0)
    with pytest.raises(ValueError):
        parse_effect("nope")


# ---------------------------------------------------------------- DSP building blocks

def test_stems_sum_back_to_the_mix(song):
    y = song[:, : SR * 6]
    stems = separate(y, SR, method="fast")
    assert set(stems) == set(STEMS)
    total = sum(stems.values())
    err = np.sqrt(np.mean((total - y) ** 2)) / np.sqrt(np.mean(y ** 2))
    assert err < 1e-3
    # the bass stem is mostly low frequencies
    spec = np.abs(np.fft.rfft(stems["bass"][0]))
    freqs = np.fft.rfftfreq(stems["bass"].shape[1], 1 / SR)
    assert spec[freqs < 200].sum() > 0.8 * spec.sum()


def test_formant_shift_keeps_pitch_and_varispeed_moves_both():
    y = _tone([57] * 4)  # A3, 220 Hz
    up = fx.stretch_and_shift(y, SR, 1.0, 4, formant=0)
    assert abs(_pitch(up) - 277.2) < 6
    slow = fx.varispeed(y, SR, 0.8)
    assert abs(slow.shape[1] / y.shape[1] - 1.25) < 0.01 and abs(_pitch(slow) - 176) < 5


def test_shift_curve_and_autotune_snap_to_the_key(song_analysis):
    y = _tone([64.4, 66.6])  # slightly flat/sharp E and F#, G major key
    tuned = autotune(y, SR, song_analysis, strength=1.0)
    midi, _, _ = track_pitch(tuned, SR)
    first, second = np.nanmedian(midi[5:30]), np.nanmedian(midi[-30:-5])
    assert abs(first - 64) < 0.25 and abs(second - 67) < 0.4 or abs(second - 66) < 0.25
    shifted = shift_curve(_tone([57])[0], SR, 12.0)
    assert abs(_pitch(np.stack([shifted, shifted])) - 440) < 12


def test_harmony_adds_a_diatonic_third(song_analysis):
    y = _tone([67] * 2)  # G
    h = harmonize(y, SR, song_analysis, "third")
    assert abs(_pitch(h) - 493.9) < 12  # B, a third above G in G major


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_voice_preset(preset, song_analysis):
    y = _tone([62, 64, 67], dur=0.4)
    carrier = np.random.default_rng(0).standard_normal(y.shape).astype(np.float32) * 0.1
    out = process(y, SR, song_analysis, VoiceOptions(preset=preset), carrier=carrier)
    assert out.shape == y.shape and np.isfinite(out).all()
    assert 0.2 < np.sqrt(np.mean(out ** 2)) / np.sqrt(np.mean(y ** 2)) < 4.5


@pytest.mark.parametrize("name", list(EFFECTS))
def test_every_effect(name, song, song_analysis):
    y = song[:, : SR * 5]
    out = EFFECTS[name][1](y, SR, song_analysis, 0.7)
    assert out.shape == y.shape and np.isfinite(out).all()


# ---------------------------------------------------------------- the whole pipeline

def _ok(r, n=None):
    a = r.audio
    assert a.shape[0] == 2 and np.isfinite(a).all() and np.abs(a).max() <= 1.0
    if n:
        assert abs(a.shape[1] / SR - n) < 0.6, a.shape[1] / SR


@pytest.mark.parametrize("mode", list(MODES))
def test_every_remix_type(mode, song):
    y = song[:, : SR * 10]
    r = transform(y, SR, TransformOptions(mode=mode))
    _ok(r)
    vs = MODES[mode].varispeed
    if vs:
        assert abs(r.audio.shape[1] / y.shape[1] - 2 ** (-vs / 12)) < 0.02
        assert r.final.key_root == (r.original.key_root + vs) % 12


def test_slowed_with_genre_keeps_the_slow_tempo(song):
    r = transform(song, SR, TransformOptions(genre=get("lofi"), mode="slowed_reverb"))
    assert abs(r.final.bpm - r.original.bpm * 2 ** (-3 / 12)) < 1  # the genre doesn't undo the slow-down


def test_voice_stems_fusion_builds_and_dj_intro(song):
    opts = TransformOptions(
        genre=get("country"), drums_from="trap", voice=VoiceOptions(preset="deeper", harmony="third", autotune=0.5),
        stems={"bass": 1.2}, builds=True, intro_bars=4, outro_bars=4, effects=["reverb=0.3", "phaser"],
        eq=(2, 0, -1), low_cut=40, high_cut=15000, width=1.2, loudness=-12, add=[default_layer("fiddle")],
    )
    r = transform(song, SR, opts)
    bar = 4 * 60 / r.final.bpm
    _ok(r)
    assert r.audio.shape[1] / SR > song.shape[1] / SR * r.original.bpm / r.final.bpm + 7 * bar
    joined = " ".join(r.notes)
    assert "voice: deeper" in joined and "bass 120%" in joined and "DJ intro 4 bars" in joined
    assert abs(20 * np.log10(np.sqrt(np.mean(r.audio ** 2))) + 12) < 1.5


def test_karaoke_removes_most_of_the_melody(song):
    y = song[:, : SR * 8]
    full = transform(y, SR, TransformOptions(stems={"vocals": 1.0, "drums": 0.999}))
    kara = transform(y, SR, TransformOptions(mode="instrumental"))
    assert "vocals 0%" in " ".join(kara.notes)
    assert not np.allclose(full.audio, kara.audio)


def test_mashup_is_fitted_to_tempo_and_key(song):
    from make_song import make_song

    other = make_song(bpm=120.0, bars=8, sr=SR, key_root=9)  # A major at 120
    r = transform(song[:, : SR * 12], SR, TransformOptions(mashup=other, mashup_part="full", mashup_level=0.8))
    _ok(r)
    note = [n for n in r.notes if n.startswith("mash-up")][0]
    assert "fitted to" in note and f"{r.final.bpm:.0f} BPM" in note


def test_reverse_and_tape_stop(song):
    y = song[:, : SR * 6]
    r = transform(y, SR, TransformOptions(reverse=True, tape_stop=True, fade_out=0, fade_in=0))
    _ok(r)
    # reversed + tape stop: the tape stop happens at the end before reversing, so the start is near-silent
    head = np.sqrt(np.mean(r.audio[:, : int(0.05 * SR)] ** 2))
    body = np.sqrt(np.mean(r.audio ** 2))
    assert head < body


# ---------------------------------------------------------------- AI producer (fake Claude)

class FakeClaude:
    def __init__(self, plan):
        self.plan, self.kwargs = plan, None
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(stop_reason="end_turn", parsed_output=self.plan)


def test_producer_turns_words_into_settings():
    from djai.producer import EffectPlan, RemixPlan, StemPlan, VoicePlan, plan_remix

    plan = RemixPlan(
        title="Porch Lights", explanation="slowed country with a deep voice", genre="country", drums_from="country",
        mode="slowed_reverb", intensity=3, pitch=40, voice=VoicePlan(preset="deeper", autotune=2),
        stems=StemPlan(vocals=1.2), add=["fiddle", "fiddle", "banjo"], effects=[EffectPlan(name="reverb", amount=0.4)],
    )
    client = FakeClaude(plan)
    p = plan_remix("sad slowed country with a deep voice and fiddle", {"bpm": 120}, client=client)
    assert client.kwargs["model"] == "claude-opus-5-5" and client.kwargs["output_format"] is RemixPlan
    assert "fiddle" in client.kwargs["messages"][0]["content"] and '"bpm": 120' in client.kwargs["messages"][0]["content"]
    assert p["genre"] == "country" and p["mode"] == "slowed_reverb" and p["drums_from"] == ""
    assert p["intensity"] == 1.5 and p["pitch"] == 12 and p["voice"]["autotune"] == 1
    assert p["add"] == ["fiddle", "banjo"] and p["fx"] == {"reverb": 0.4} and p["stems"] == {"vocals": 1.2}

    from djai.web import params_to_options

    opts = params_to_options(p)
    assert opts.genre.name == "country" and opts.mode == "slowed_reverb" and opts.voice.preset == "deeper"
    assert [l.sound for l in opts.add] == ["fiddle", "banjo"] and opts.effects == ["reverb=0.4"]


def test_a_reversed_remix_is_labelled_back_to_front(song):
    fwd, back = (transform(song, SR, TransformOptions(genre="house", reverse=r, fade_out=0)) for r in (False, True))
    n = back.audio.shape[1] / SR
    assert [s["name"] for s in back.sections] == [s["name"] for s in fwd.sections][::-1]
    assert abs(back.sections[-1]["end"] + fwd.sections[0]["start"] - n) < 0.1 and all(s["end"] > s["start"] for s in back.sections)


def test_an_instrumental_has_no_singer_even_after_voice_louder(song):
    r = transform(song, SR, TransformOptions(mode="instrumental", stems={"vocals": 1.25}, separation="fast"))
    assert r.vocals == 0 and r.summary()["vocals"] == 0
