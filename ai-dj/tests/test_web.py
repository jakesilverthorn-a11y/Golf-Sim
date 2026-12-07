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
