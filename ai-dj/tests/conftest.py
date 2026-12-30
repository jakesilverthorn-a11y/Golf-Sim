import os
import sys
import tempfile

import pytest

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="djai-tests-")  # never the real settings, presets or remixes
os.environ["DJAI_NO_MODELS"] = "1"  # tests run offline, with the signal-processing fallbacks

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_song import make_song  # noqa: E402

SR = 44100


@pytest.fixture(scope="session")
def song():
    """8 bars of a I-V-vi-IV song in G major at 100 BPM, first downbeat at 0.25 s."""
    return make_song(bpm=100.0, bars=8, sr=SR)


@pytest.fixture(scope="session")
def song_analysis(song):
    from djai.analysis import analyze

    return analyze(song, SR)
