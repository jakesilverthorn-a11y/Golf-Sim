"""Desktop-specific server features and settings storage (no window is opened)."""

import os

import pytest

from djai import settings
from djai.audio import save
from djai.web import create_app

SR = 44100


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path / "cfg")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    return tmp_path


def test_settings_roundtrip_never_reveals_keys(cfg):
    c = create_app(str(cfg / "work"), desktop=True).test_client()
    assert c.get("/api/settings").get_json()["anthropic"] is False
    st = c.post("/api/settings", json={"anthropic_api_key": "sk-ant-test", "bogus": "x"}).get_json()
    assert st["anthropic"] is True and "sk-ant-test" not in str(st)
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-test"
    assert settings.load() == {"anthropic_api_key": "sk-ant-test"}
    # a blank value removes the key
    assert c.post("/api/settings", json={"anthropic_api_key": " "}).get_json()["anthropic"] is False
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_desktop_opens_songs_by_path(cfg, song):
    path = str(cfg / "My Song.wav")
    save(path, song[:, : SR * 6], SR)
    c = create_app(str(cfg / "work"), desktop=True).test_client()
    r = c.post("/api/open_path", json={"path": path})
    assert r.status_code == 200
    d = r.get_json()
    assert d["analysis"]["name"] == "My Song.wav"
    assert c.get(d["url"]).status_code == 200
    assert c.post("/api/open_path", json={"path": str(cfg / "missing.mp3")}).status_code == 400
    assert c.get("/api/options").get_json()["desktop"] is True


def test_save_result_copies_mix(cfg, monkeypatch):
    from djai.desktop import Api

    work = cfg / "work"
    work.mkdir()
    (work / "abc.mp3").write_bytes(b"ID3fake")
    dest = cfg / "out" / "Song (country).mp3"
    dest.parent.mkdir()
    api = Api(str(work))
    monkeypatch.setattr(Api, "_dialog", lambda self, kind, **kw: str(dest))
    assert api.save_result("abc.mp3", 'Song (country).mp3') == str(dest)
    assert dest.read_bytes() == b"ID3fake"
    assert settings.status()["output_dir"] == str(dest.parent)
    assert api.save_result("../../etc/passwd", "x.mp3") is None
