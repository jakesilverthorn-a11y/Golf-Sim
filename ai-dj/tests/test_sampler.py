import json
import os

import numpy as np
import pytest

from djai import sampler
from djai.instruments import SAMPLED, VOICES, render_note

NAMES = [n for n in json.load(open(os.path.join(sampler.HERE, "index.json"))) if n != "percussion"]


def pitch(x, sr, near):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x)))
    f = np.fft.rfftfreq(8 * len(x), 1 / sr)
    cents = np.linspace(-90, 90, 361)
    return near * 2 ** (cents[np.argmax(sum(np.sqrt(np.interp(near * k * 2 ** (cents / 1200), f, spec)) for k in (1, 2, 3)))] / 1200)


@pytest.mark.parametrize("name", [n for n in NAMES if n not in ("orchhit", "distguitar", "choir", "strings")])
def test_recorded_notes_play_in_tune(name):
    rows, notes, _ = sampler._notes(name)
    m = notes[len(notes) // 2] + 1.4  # between two recordings
    f = 440 * 2 ** ((m - 69) / 12)
    for take in (0, 1):
        x = sampler.play(name, 44100, f, 0.6, take=take)
        assert abs(1200 * np.log2(pitch(x[4000:], 44100, f) / f)) < 15, (name, take)


def test_notes_can_outlast_their_recording():
    x = sampler.play("strings", 44100, 440.0, 6.0)
    late = np.sqrt(np.mean(x[int(5 * 44100) : int(5.8 * 44100)] ** 2))
    assert late > 0.3 * np.sqrt(np.mean(x[44100 : 2 * 44100] ** 2))
    assert np.abs(np.diff(x)).max() < 0.2  # goes round without a click
    assert abs(x[-1]) < 1e-3


@pytest.mark.parametrize("sound", sorted(SAMPLED))
def test_real_instruments_are_solid_in_mono(sound):
    x = render_note(sound, 44100, (110.0 if sound in ("upright", "power") else 440.0,), 0.4)
    assert x.shape[0] == 2 and np.isfinite(x).all() and 0.02 < np.abs(x).max() < 2.5
    assert np.sqrt(np.mean(x.mean(0) ** 2)) > 0.55 * np.sqrt(np.mean(x**2))


def test_every_file_comes_with_its_licence():
    assert "Permission is hereby granted" in open(os.path.join(sampler.HERE, "LICENSE.txt"), encoding="utf-8").read()
    assert {"bongo", "timbale", "agogo", "horn", "sax"} <= set(VOICES)
