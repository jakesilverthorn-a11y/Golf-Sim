"""Generative AI re-styling with Meta's MusicGen-Melody.

MusicGen-Melody listens to the melody of the input (as a chromagram) and writes brand-new
music in the style you describe in text, following that melody. That is the "real" genre
transfer: a country prompt gets actual guitars and fiddles instead of layered synths.

Two backends:
  replicate  - runs in the cloud on replicate.com. Needs REPLICATE_API_TOKEN. No GPU needed.
  local      - runs on your machine with Hugging Face transformers + torch. A GPU is strongly
               recommended (CPU works but takes minutes per 30 s chunk).

MusicGen writes at most ~30 s at a time, so songs are cut into bar-aligned chunks that
are generated one by one and crossfaded back together.
"""

from __future__ import annotations

import io
import os
import time
from typing import Callable

import librosa
import numpy as np
import soundfile as sf

from .audio import as_stereo, to_mono

CHUNK_SECONDS = 28.0
OVERLAP = 0.5
MUSICGEN_SR = 32000


def chunk_bounds(duration: float, beats: np.ndarray | None, max_len: float = CHUNK_SECONDS) -> list[tuple[float, float]]:
    """Split [0, duration] into pieces <= max_len, cutting on bar lines where possible."""
    bars = np.asarray(beats[::4]) if beats is not None and len(beats) > 4 else np.array([])
    bounds, start = [], 0.0
    while start < duration - 0.5:
        end = min(duration, start + max_len)
        if end < duration and len(bars):
            cands = bars[(bars > start + max_len * 0.5) & (bars <= end)]
            if len(cands):
                end = float(cands[-1])
        bounds.append((start, end))
        start = end
    return bounds or [(0.0, duration)]


def _align(generated: np.ndarray, reference: np.ndarray, sr: int, max_shift: float = 0.5) -> np.ndarray:
    """Shift `generated` so its rhythmic onsets line up with `reference` (within +/- max_shift s)."""
    hop = 128  # ~3 ms resolution at 44.1 kHz
    g = librosa.onset.onset_strength(y=to_mono(generated), sr=sr, hop_length=hop)
    r = librosa.onset.onset_strength(y=to_mono(reference), sr=sr, hop_length=hop)
    n = min(len(g), len(r))
    if n < 16:
        return generated
    g, r = g[:n] - g[:n].mean(), r[:n] - r[:n].mean()
    lags = int(max_shift * sr / hop)
    scores = [np.dot(np.roll(g, k), r) for k in range(-lags, lags + 1)]
    shift = (int(np.argmax(scores)) - lags) * hop
    if shift > 0:
        return np.pad(generated, ((0, 0), (shift, 0)))[:, : generated.shape[1]]
    if shift < 0:
        return np.pad(generated[:, -shift:], ((0, 0), (0, -shift)))
    return generated


def _crossfade_join(pieces: list[np.ndarray], starts: list[int], total: int, fade: int) -> np.ndarray:
    out = np.zeros((2, total), dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)
    for piece, s in zip(pieces, starts):
        n = min(piece.shape[1], total - s)
        w = np.ones(n, dtype=np.float32)
        k = min(fade, n // 2)
        if k:
            if s > 0:
                w[:k] = np.linspace(0, 1, k)
            if s + n < total:
                w[-k:] = np.linspace(1, 0, k)
        out[:, s : s + n] += piece[:, :n] * w
        weight[s : s + n] += w
    return out / np.maximum(weight, 1e-3)


# ---------------------------------------------------------------- backends

class ReplicateBackend:
    """meta/musicgen on Replicate (https://replicate.com/meta/musicgen)."""

    API = "https://api.replicate.com/v1"

    def __init__(self, token: str | None = None, model_version: str = "stereo-melody-large"):
        import requests

        self.requests = requests
        self.token = token or os.environ.get("REPLICATE_API_TOKEN")
        if not self.token:
            raise RuntimeError("Set REPLICATE_API_TOKEN (get one at https://replicate.com/account/api-tokens) to use --ai replicate")
        self.headers = {"Authorization": f"Bearer {self.token}"}
        self.model_version = model_version
        self._version_id: str | None = None

    def _version(self) -> str:
        if not self._version_id:
            r = self.requests.get(f"{self.API}/models/meta/musicgen", headers=self.headers, timeout=60)
            r.raise_for_status()
            self._version_id = r.json()["latest_version"]["id"]
        return self._version_id

    def _upload(self, wav_bytes: bytes) -> str:
        r = self.requests.post(
            f"{self.API}/files", headers=self.headers, timeout=120,
            files={"content": ("melody.wav", wav_bytes, "audio/wav")},
        )
        r.raise_for_status()
        return r.json()["urls"]["get"]

    def generate(self, melody: np.ndarray, sr: int, prompt: str, seconds: float) -> tuple[np.ndarray, int]:
        buf = io.BytesIO()
        sf.write(buf, melody.T, sr, format="WAV", subtype="PCM_16")
        audio_url = self._upload(buf.getvalue())
        body = {
            "version": self._version(),
            "input": {
                "prompt": prompt,
                "input_audio": audio_url,
                "model_version": self.model_version,
                "duration": max(1, int(np.ceil(seconds))),
                "continuation": False,
                "normalization_strategy": "loudness",
                "output_format": "wav",
            },
        }
        r = self.requests.post(f"{self.API}/predictions", headers={**self.headers, "Prefer": "wait=60"}, json=body, timeout=120)
        r.raise_for_status()
        pred = r.json()
        while pred["status"] not in ("succeeded", "failed", "canceled"):
            time.sleep(3)
            pred = self.requests.get(pred["urls"]["get"], headers=self.headers, timeout=60).json()
        if pred["status"] != "succeeded":
            raise RuntimeError(f"Replicate prediction {pred['status']}: {pred.get('error')}")
        output = pred["output"]
        url = output[0] if isinstance(output, list) else output
        audio = self.requests.get(url, timeout=300).content
        data, out_sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        return as_stereo(data.T), out_sr


class LocalBackend:
    """facebook/musicgen-melody through Hugging Face transformers."""

    def __init__(self, model_id: str = "facebook/musicgen-melody"):
        try:
            import torch
            from transformers import AutoProcessor, MusicgenMelodyForConditionalGeneration
        except ImportError as e:
            raise RuntimeError("--ai local needs: pip install torch transformers") from e
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = MusicgenMelodyForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.sr = self.model.config.audio_encoder.sampling_rate

    def generate(self, melody: np.ndarray, sr: int, prompt: str, seconds: float) -> tuple[np.ndarray, int]:
        mono = librosa.resample(to_mono(melody), orig_sr=sr, target_sr=self.sr)
        inputs = self.processor(audio=mono, sampling_rate=self.sr, text=[prompt], padding=True, return_tensors="pt").to(self.device)
        tokens = int(seconds * self.model.config.audio_encoder.frame_rate) + 4
        with self.torch.no_grad():
            out = self.model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=tokens)
        return as_stereo(out[0].cpu().float().numpy()), self.sr


BACKENDS = {"replicate": ReplicateBackend, "local": LocalBackend}


def render_with_ai(y: np.ndarray, sr: int, prompt: str, backend: str = "replicate", beats: np.ndarray | None = None,
                   progress: Callable[[str], None] | None = None, client=None) -> np.ndarray:
    """Re-imagine `y` in the style described by `prompt`, keeping its melody and length."""
    say = progress or (lambda m: None)
    if client is None:
        if backend not in BACKENDS:
            raise ValueError(f"unknown AI backend '{backend}'. Choose from: {', '.join(BACKENDS)}")
        client = BACKENDS[backend]()
    duration = y.shape[1] / sr
    bounds = chunk_bounds(duration, beats)
    pieces, starts = [], []
    for i, (a, b) in enumerate(bounds):
        say(f"AI chunk {i + 1}/{len(bounds)} ({a:.0f}s-{b:.0f}s)")
        s0 = int(a * sr)
        s1 = min(y.shape[1], int((b + OVERLAP) * sr))
        ref = y[:, s0:s1]
        gen, gen_sr = client.generate(ref, sr, prompt, (s1 - s0) / sr)
        if gen_sr != sr:
            gen = np.stack([librosa.resample(ch, orig_sr=gen_sr, target_sr=sr) for ch in gen])
        gen = gen[:, : ref.shape[1]]
        if gen.shape[1] < ref.shape[1]:
            gen = np.pad(gen, ((0, 0), (0, ref.shape[1] - gen.shape[1])))
        pieces.append(_align(gen, ref, sr))
        starts.append(s0)
    return _crossfade_join(pieces, starts, y.shape[1], int(OVERLAP * sr))
