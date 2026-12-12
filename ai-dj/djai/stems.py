"""Split a song into stems: vocals, drums, bass and other (everything else).

Two engines:
  demucs - Meta's Demucs neural network (pip install demucs). Studio-grade separation; a
           GPU makes it fast, a CPU takes about the length of the song.
  fast   - built in, no extra installs. Combines harmonic/percussive separation, a bass
           split and REPET-SIM (vocals are what doesn't repeat; backing tracks do), weighted
           towards centre-panned sound. Good enough for re-styling and voice effects;
           some bleed between stems is expected.
"""

from __future__ import annotations

from typing import Callable

import librosa
import numpy as np


STEMS = ("vocals", "drums", "bass", "other")
BASS_CUTOFF = 140.0


def demucs_available() -> bool:
    try:
        import demucs.apply  # noqa: F401
        import demucs.pretrained  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def separate(y: np.ndarray, sr: int, method: str = "auto", progress: Callable[[str], None] | None = None) -> dict[str, np.ndarray]:
    """Return {"vocals", "drums", "bass", "other"}, each stereo and the same length as y."""
    say = progress or (lambda m: None)
    if method == "auto":
        method = "demucs" if demucs_available() else "fast"
    if method == "demucs":
        say("separating vocals, drums, bass and instruments (Demucs)")
        return _separate_demucs(y, sr)
    if method != "fast":
        raise ValueError(f"unknown separation method '{method}'")
    say("separating vocals, drums, bass and instruments")
    return _separate_fast(y, sr)


# ---------------------------------------------------------------- fast (built in)

def _repetition(S: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """REPET-SIM: for each frame, the median of the most similar frames elsewhere in the song.

    Backing tracks repeat (verses, choruses, loops), so this estimates the accompaniment;
    whatever is left over is mostly the lead vocal. Runs on every other frame in ~45 s chunks
    to keep it quick.
    """
    small = S[:, ::2]
    eff_hop = hop * 2
    frames = small.shape[1]
    chunk = max(64, int(45 * sr / eff_hop))
    width = max(2, int(round(2.0 * sr / eff_hop)))  # don't match frames within 2 s of each other
    rep = np.empty_like(small)
    for start in range(0, frames, chunk):
        seg = small[:, start : start + chunk]
        if seg.shape[1] <= 2 * width + 2:
            rep[:, start : start + chunk] = np.median(small, axis=1, keepdims=True)
            continue
        rep[:, start : start + chunk] = librosa.decompose.nn_filter(seg, aggregate=np.median, metric="cosine", width=width)
    rep = np.repeat(rep, 2, axis=1)[:, : S.shape[1]]
    return np.minimum(S, rep)


def _separate_fast(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Everything happens on one STFT grid: masks come from the mono mix, then apply per channel."""
    n = y.shape[1]
    n_fft, hop = 2048, 512
    X = np.stack([librosa.stft(ch, n_fft=n_fft, hop_length=hop) for ch in y])
    mono = np.abs(X.mean(axis=0))
    m_harm, m_perc = librosa.decompose.hpss(mono, margin=1.0, mask=True)  # masks sum to 1: stems add back up to the song
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    low = np.clip((BASS_CUTOFF * 1.25 - freqs) / (BASS_CUTOFF * 0.5), 0, 1)[:, None]  # soft crossover
    band = (np.clip((freqs - 90) / 110, 0, 1) * np.clip((9000 - freqs) / 3000, 0, 1))[:, None]  # voice range

    upper_mag = mono * m_harm * (1 - low)
    rep = _repetition(upper_mag, sr, hop)
    mask_v = librosa.util.softmask(upper_mag - rep, 4.0 * rep, power=2)
    if not np.allclose(y[0], y[1]):
        L, R = np.abs(X[0]), np.abs(X[1])
        centre = (1 - np.abs(L - R) / (L + R + 1e-9)) ** 2  # 1 = dead centre, 0 = hard panned
    else:
        centre = 1.0
    m_vocal = m_harm * (1 - low) * mask_v * band * centre
    masks = {
        "vocals": m_vocal,
        "drums": m_perc,
        "bass": m_harm * low,
        "other": m_harm * (1 - low) - m_vocal,
    }
    return {
        name: np.stack([librosa.istft(X[c] * m, hop_length=hop, length=n) for c in range(2)]).astype(np.float32)
        for name, m in masks.items()
    }


# ---------------------------------------------------------------- demucs

_MODEL = None


def _separate_demucs(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    global _MODEL
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if _MODEL is None:
        _MODEL = get_model("htdemucs")
        _MODEL.eval()
    model = _MODEL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wav = y
    if sr != model.samplerate:
        wav = np.stack([librosa.resample(ch, orig_sr=sr, target_sr=model.samplerate) for ch in y])
    t = torch.tensor(wav, dtype=torch.float32)
    ref = t.mean(0)
    t = (t - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, t[None], device=device, split=True, overlap=0.25, progress=False)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    result = {}
    for name, src in zip(model.sources, out.cpu().numpy()):
        if sr != model.samplerate:
            src = np.stack([librosa.resample(ch, orig_sr=model.samplerate, target_sr=sr) for ch in src])
        result[name] = np.asarray(src[:, : y.shape[1]], dtype=np.float32)
        if result[name].shape[1] < y.shape[1]:
            result[name] = np.pad(result[name], ((0, 0), (0, y.shape[1] - result[name].shape[1])))
    return {k: result.get(k, np.zeros_like(y)) for k in STEMS}


def mix_stems(stems: dict[str, np.ndarray], gains: dict[str, float]) -> np.ndarray:
    """Weighted sum of stems; missing gains count as 1."""
    out = None
    for name, audio in stems.items():
        g = gains.get(name, 1.0)
        if g == 0:
            continue
        out = audio * g if out is None else out + audio * g
    if out is None:
        out = np.zeros_like(next(iter(stems.values())))
    return out.astype(np.float32)
