import io
import time

from djai.audio import save
from djai.web import create_app

SR = 44100


def test_upload_transform_and_download(song, tmp_path):
    app = create_app(str(tmp_path / "work"))
    c = app.test_client()
    opts = c.get("/api/options").get_json()
    assert "country" in [g["name"] for g in opts["genres"]] and "banjo" in opts["instruments"]
    assert "<title>AI DJ</title>" in c.get("/").get_data(as_text=True)

    wav = tmp_path / "s.wav"
    save(str(wav), song[:, : SR * 8], SR)
    r = c.post("/api/upload", data={"file": (io.BytesIO(wav.read_bytes()), "song.wav")}, content_type="multipart/form-data")
    assert r.status_code == 200, r.data
    song_id = r.get_json()["id"]

    job = c.post("/api/transform", json={"id": song_id, "genre": "country", "add": ["banjo"], "fx": ["reverb"], "pitch": 2}).get_json()["job"]
    for _ in range(120):
        st = c.get(f"/api/jobs/{job}").get_json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    assert st["summary"]["result"]["key"] == "A major"
    audio = c.get(st["url"])
    assert audio.status_code == 200 and len(audio.data) > 10000


def test_rejects_bad_input(tmp_path):
    c = create_app(str(tmp_path)).test_client()
    assert c.post("/api/upload", data={"file": (io.BytesIO(b"x"), "evil.exe")}, content_type="multipart/form-data").status_code == 400
    assert c.post("/api/transform", json={"id": "../../etc"}).status_code == 404
    assert c.post("/api/open_path", json={"path": "/etc/passwd"}).status_code == 403  # browser mode


def test_full_remix_request_from_the_app(song, tmp_path):
    """The UI's request shape: edited parts, voice, stems, mash-up, effects with amounts, WAV output."""
    c = create_app(str(tmp_path / "work")).test_client()
    o = c.get("/api/options").get_json()
    assert {"modes", "voices", "harmonies", "colours", "instrument_categories", "default_parts", "genre_categories"} <= set(o)
    assert any(m["name"] == "nightcore" for m in o["modes"]) and any(v["name"] == "robot" for v in o["voices"])
    fused = c.get("/api/genre?genre=country&drums_from=trap").get_json()
    assert fused["label"] == "Country + Trap" and fused["layers"]
    assert c.get("/api/genre?genre=nope").status_code == 404

    wav = tmp_path / "s.wav"
    save(str(wav), song[:, : SR * 8], SR)
    ids = []
    for name in ("a.wav", "b.wav"):
        r = c.post("/api/upload", data={"file": (io.BytesIO(wav.read_bytes()), name)}, content_type="multipart/form-data")
        ids.append(r.get_json()["id"])
    layers = [dict(l, mute=(i == 0)) for i, l in enumerate(fused["layers"])]
    layers[1]["pattern"] = "x.x.x.x.x.x.x.x."
    body = {
        "id": ids[0], "genre": "country", "drums_from": "trap", "layers": layers,
        "add": [{"sound": "fiddle", "pattern": "x...x...x...x...", "notes": "A", "octave": 4, "gain_db": -10}],
        "mode": "stutter", "voice": {"preset": "robot", "harmony": "fifth"}, "stems": {"drums": 0.2},
        "mashup_id": ids[1], "mashup_part": "drums", "fx": {"chorus": 0.4, "gate": 0.5},
        "eq": [1, 0, -1], "width": 1.3, "loudness": -12, "intro_bars": 4, "format": "wav",
    }
    job = c.post("/api/transform", json=body).get_json()["job"]
    for _ in range(300):
        st = c.get(f"/api/jobs/{job}").get_json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", st
    assert st["file"].endswith(".wav")
    notes = " ".join(st["summary"]["notes"])
    assert "voice: robot" in notes and "mash-up" in notes and "DJ intro 4 bars" in notes


def test_plan_needs_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = create_app(str(tmp_path)).test_client()
    r = c.post("/api/plan", json={"text": "make it nightcore"})
    assert r.status_code == 400 and "Anthropic" in r.get_json()["error"]
    assert c.post("/api/plan", json={"text": ""}).status_code == 400


def test_remixes_run_one_at_a_time(song, tmp_path, monkeypatch):
    import threading

    from djai import pipeline

    running, most, guard = [0], [0], threading.Lock()

    def slow(*a, **k):
        with guard:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.3)
        with guard:
            running[0] -= 1
        raise RuntimeError("done")

    monkeypatch.setattr(pipeline, "transform", slow)
    c = create_app(str(tmp_path / "work")).test_client()
    wav = tmp_path / "s.wav"
    save(str(wav), song[:, : SR * 8], SR)
    sid = c.post("/api/upload", data={"file": (io.BytesIO(wav.read_bytes()), "s.wav")}, content_type="multipart/form-data").get_json()["id"]
    jobs = [c.post("/api/transform", json={"id": sid, "genre": "edm"}).get_json()["job"] for _ in range(2)]
    for _ in range(100):
        got = [c.get(f"/api/jobs/{j}").get_json() for j in jobs]
        if all(g["status"] != "running" for g in got):
            break
        time.sleep(0.1)
    assert [g["status"] for g in got] == ["error", "error"] and most[0] == 1
