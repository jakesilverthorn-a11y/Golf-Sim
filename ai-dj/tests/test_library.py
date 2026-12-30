"""Progress, Cancel, and remixes and presets that are still there after the app is closed."""

import io
import time

import pytest

from djai import library, pipeline, settings
from djai.audio import save
from djai.progress import STAGES, Cancelled, Tracker
from djai.web import _needs_stems, create_app

SR = 44100


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path / "cfg")
    return tmp_path


def _load(c, song, tmp_path):
    save(str(tmp_path / "s.wav"), song[:, : SR * 8], SR)
    data = {"file": (io.BytesIO((tmp_path / "s.wav").read_bytes()), "My Song.wav")}
    return c.post("/api/upload", data=data, content_type="multipart/form-data").get_json()["id"]


def _wait(c, job):
    for _ in range(600):
        st = c.get(f"/api/jobs/{job}").get_json()
        if st["status"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError(st)


def test_progress_only_goes_forward_and_learns_this_computers_speed(cfg):
    now = [0.0]
    t = Tracker(180, clock=lambda: now[0])
    seen = []
    for msg, sec in [("analysing tempo, key and chords", 10), ("isolating the vocals: 0%", 50), ("isolating the vocals: 50%", 50), ("mastering", 4)]:
        t.hear(msg)
        now[0] += sec
        seen.append(t.state()["progress"])
    assert seen == sorted(seen) and 0 < seen[0] and seen[-1] < 1
    t.finish()
    fresh = Tracker(180)
    assert abs(fresh.expect["vocals"] - 100) < 1 and abs(fresh.expect["drums"] - 3 * STAGES["drums"][1]) < 1


def test_half_way_through_a_stage_means_as_long_again(cfg):
    now = [0.0]
    t = Tracker(180, ("vocals",), clock=lambda: now[0])
    t.hear("isolating the vocals: 0%")
    now[0] = 30
    t.hear("isolating the vocals: 50%")
    assert abs(t.state()["left"] - 30) <= 1


def test_damaged_files_are_no_reason_to_stop(cfg):
    (cfg / "cfg").mkdir()
    (cfg / "cfg" / "timing.json").write_text("[1, 2")
    (cfg / "cfg" / "presets.json").write_text('["no"]')
    (cfg / "cfg" / "remixes").mkdir()
    (cfg / "cfg" / "remixes" / "abcdef.json").write_text("{")
    assert Tracker(60).state()["left"] > 0 and library.presets() == {"presets": {}, "last": {}} and library.remixes() == []


def test_cancel_stops_the_work_and_frees_the_app(cfg, song, monkeypatch):
    def slow(*a, progress=None, **k):
        for _ in range(400):
            try:
                progress("isolating the vocals: 10%")
            except Exception:  # like the real "carry on without it" handlers
                pass
            time.sleep(0.02)

    monkeypatch.setattr(pipeline, "transform", slow)
    c = create_app(str(cfg / "work")).test_client()
    sid = _load(c, song, cfg)
    job = c.post("/api/transform", json={"id": sid, "genre": "edm"}).get_json()["job"]
    time.sleep(0.2)
    c.post(f"/api/jobs/{job}/cancel")
    assert _wait(c, job)["status"] == "cancelled" and library.remixes() == []
    assert not issubclass(Cancelled, Exception)
    monkeypatch.setattr(pipeline, "transform", lambda *a, **k: 1 / 0)
    assert _wait(c, c.post("/api/transform", json={"id": sid}).get_json()["job"])["status"] == "error"
    assert c.post("/api/jobs/nothing/cancel").status_code == 404


def test_remixes_and_presets_survive_a_restart(cfg, song):
    c = create_app(str(cfg / "one")).test_client()
    sid = _load(c, song, cfg)
    st = _wait(c, c.post("/api/transform", json={"id": sid, "tempo": 1.1, "label": "faster"}).get_json()["job"])
    assert st["status"] == "done" and st["progress"] == 1.0
    c.post("/api/presets", json={"presets": {"mine": {"genre": "edm"}}, "bogus": 1})

    c = create_app(str(cfg / "two")).test_client()  # the app, opened again
    (r,) = c.get("/api/remixes").get_json()
    assert (r["song"], r["label"], r["params"]["tempo"]) == ("My Song", "faster", 1.1) and len(r["summary"]["peaks"]) == 600
    assert c.get(r["url"]).status_code == 200
    assert c.get("/api/presets").get_json() == {"presets": {"mine": {"genre": "edm"}}, "last": {}}
    assert c.delete("/api/remixes/..%2Fsettings").get_json() != {"ok": True}
    assert c.delete(f"/api/remixes/{r['id']}").get_json()["ok"] and c.get("/api/remixes").get_json() == []


def test_oldest_remixes_make_room(cfg, monkeypatch):
    monkeypatch.setattr(library, "KEPT", 3)
    import os
    for i in range(5):
        name = f"aaaaaa{i}.mp3"
        open(os.path.join(library.folder(), name), "wb").close()
        library.add({"id": f"aaaaaa{i}", "file": name})
        time.sleep(0.01)
    assert [r["id"] for r in library.remixes()] == ["aaaaaa4", "aaaaaa3", "aaaaaa2"]
    assert len(os.listdir(library.folder())) == 6


def test_only_settings_that_need_it_take_the_song_apart():
    assert _needs_stems({"genre": "edm"}) and _needs_stems({"voice": {"preset": "robot"}}) and _needs_stems({"stems": {"drums": 0}})
    assert _needs_stems({"mode": "instrumental"}) and _needs_stems({"mode": "extended"})
    assert not _needs_stems({"mode": "nightcore", "voice": {"preset": "natural", "harmony": "none"}, "stems": {"vocals": 1}})


def test_times_are_read_the_way_people_write_them():
    from djai.progress import times

    assert times("1:46, 0:45") == [45, 106] and times("45 and 1:46.5") == [45, 106.5]
    assert times("") == times(None) == [] and times([106, 45]) == [45, 106] and times("1:02:03") == [3723]
    for bad in ("chorus", "1:x", "-5", "1:2:3:4", "nan"):
        with pytest.raises(ValueError, match="1:05"):
            times(bad)


def test_failures_are_explained_in_plain_sentences():
    import errno

    from djai.claude import explain
    from djai.progress import times

    with pytest.raises(ValueError) as e:
        times("soon")
    assert explain(e.value) == "'soon' is not a time. Write when the chorus starts like 1:05."
    assert "memory" in explain(MemoryError()) and "disk is full" in explain(OSError(errno.ENOSPC, "x"))
    assert "KeyError" in explain(KeyError("tempo"))  # the rest still says what it was, for whoever reads the log
