"""Neural models: downloaded once on first use, checked, and run on the CPU with ONNX Runtime."""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from typing import Callable

from . import settings

_UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
# name -> (url, sha256, size in bytes)
MODELS: dict[str, tuple[str, str, int]] = {
    "vocals": (_UVR + "UVR-MDX-NET-Voc_FT.onnx", "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111", 66762490),
    "drums": (_UVR + "kuielab_b_drums.onnx", "a6fecee758059b33ed99f6dabba297439b3e7cacfac4b1097bd324aff8052208", 21930313),
    "bass": (_UVR + "kuielab_b_bass.onnx", "b4b7080fe501d0bece62076c5d4eda4d6590c5207ed78ec84a57bac0740a061d", 29703204),
    "dry": (_UVR + "Reverb_HQ_By_FoxJoy.onnx", "233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80", 66780123),
    "beats": ("https://raw.githubusercontent.com/mosynthkey/beat_this_cpp/07ab790a9ec2eda8093d52d249e3ec4f0510ee72/onnx/beat_this.onnx",
              "c5c1466e08abdb03fdeb50668a06f244b787d564c212490482231a9cfbe9ccbd", 83077778),
    "instruments": ("https://huggingface.co/mispeech/ced-tiny/resolve/ace276d29dd0bb3f3517b0fa8cf300738c409019/model.onnx",
                    "3890f227660be71886ff48633d11a731993e0206db8a486781412c28a0873435", 6681767),
}
_sessions: dict[str, object] = {}
_lock = threading.Lock()


def models_dir() -> str:
    return os.environ.get("DJAI_MODELS") or os.path.join(settings.config_dir(), "models")


def runtime_available() -> bool:
    if os.environ.get("DJAI_NO_MODELS"):
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def fetch(name: str, progress: Callable[[str], None] | None = None) -> str:
    """Path to a model file, downloading it the first time."""
    url, sha, size = MODELS[name]
    path = os.path.join(models_dir(), f"{name}-{sha[:8]}.onnx")
    if os.path.isfile(path) and os.path.getsize(path) == size:
        return path
    os.makedirs(models_dir(), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    digest, done, shown = hashlib.sha256(), 0, -1
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress and (step := done * 4 // size) != shown:
                    shown = step
                    progress(f"downloading the {name} model (first time only): {min(100, done * 100 // size)}%")
        if digest.hexdigest() != sha:
            raise RuntimeError(f"the downloaded {name} model is damaged; please try again")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def session(name: str, progress: Callable[[str], None] | None = None):
    """An ONNX Runtime session for a model (kept loaded)."""
    with _lock:
        if name not in _sessions:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            # give memory back after every run: keeping it (the default) held 10 GB or more by the
            # end of a song, enough to bring a 16 GB computer to a standstill
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            _sessions[name] = ort.InferenceSession(fetch(name, progress), so, providers=["CPUExecutionProvider"])
        return _sessions[name]
