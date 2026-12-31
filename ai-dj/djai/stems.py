"""Split a song into stems: vocals, drums, bass and other (everything else).

Engines:
  neural - MDX-Net networks run on the CPU with ONNX Runtime (models download on first use).
           Clean, isolated vocals; this is what makes a remix sound like a remix.
  demucs - Meta's Demucs, if you installed it yourself (pip install demucs).
  fast   - signal processing only; no downloads, noticeable bleed. The offline fallback.
"""

from __future__ import annotations

from typing import Callable

import glob
import hashlib
import json
import os
from collections import OrderedDict

import librosa
import numpy as np
from scipy import fft as sfft

from . import models, settings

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
    if method not in ("auto", "neural", "demucs", "fast"):
        raise ValueError(f"unknown separation method '{method}'")
    key = f"{method}-{sr}-{hashlib.sha1(np.ascontiguousarray(y).tobytes()).hexdigest()}"
    if key in _CACHE:
        say("using the stems already separated for this song")
        _CACHE.move_to_end(key)
        return {k: _unpack(*v) for k, v in _CACHE[key].items()}
    if method not in ("fast", "demucs") and (saved := _recall(_file_key(y, sr), STEMS, y.shape[1])):
        say("using the stems saved from the last time you used this song")
        return _remember(key, saved)
    out, cacheable = None, True
    if method == "neural" or (method == "auto" and models.runtime_available()):
        try:
            out = _separate_neural(y, sr, say)
            _keep(_file_key(y, sr), out, sr)
        except Exception as e:
            if method == "neural":
                raise
            say(f"neural separation unavailable ({e}); using the basic splitter, expect lower quality")
            cacheable = False
    if out is None and method == "demucs":
        say("separating vocals, drums, bass and instruments (Demucs)")
        out = _separate_demucs(y, sr)
    if out is None:
        say("separating vocals, drums, bass and instruments (basic splitter)")
        out = _separate_fast(y, sr)
    return _remember(key, out) if cacheable else out


def prepare(y: np.ndarray, sr: int, say=lambda m: None) -> None:
    """Do the slow part of a remix ahead of time: the stems and the dry vocal."""
    vocals = separate(y, sr, progress=say)["vocals"]
    dry_vocal(vocals, sr, say)
    words_of(vocals, sr, say)


def words_of(vocals: np.ndarray, sr: int, say=lambda m: None) -> list:
    """What is sung and when (words.listen), written down once per song and kept beside its stems."""
    from . import words

    path = os.path.join(stems_dir(), f"{_file_key(vocals, sr)}.words2.json")  # 2: the first ones missed whole choruses
    try:
        with open(path, encoding="utf-8") as f:
            return [(float(a), float(b), str(w)) for a, b, w in json.load(f)]
    except (OSError, ValueError, TypeError):
        pass
    say("finding the chorus: listening for the words that come back")
    found = words.listen(vocals, sr, say)
    if found:
        try:
            os.makedirs(stems_dir(), exist_ok=True)
            with open(path + ".part", "w", encoding="utf-8") as f:
                json.dump(found, f)
            os.replace(path + ".part", path)
        except OSError:
            pass
    return found


def _pack(v: np.ndarray) -> tuple[np.ndarray, float]:
    peak = float(np.abs(v).max()) or 1.0
    return np.round(v / peak * 32767).astype(np.int16), peak


def _unpack(v: np.ndarray, peak: float) -> np.ndarray:
    return v.astype(np.float32) / 32767 * peak


def _remember(key: str, stems: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Returns what a later look-up will give, to the bit: the dry vocal is filed under its sound."""
    _CACHE[key] = {k: _pack(v) for k, v in stems.items()}
    while len(_CACHE) > 2:
        _CACHE.popitem(last=False)
    return {k: _unpack(*v) for k, v in _CACHE[key].items()}


# ---- on disk, so a song only has to be taken apart once, even after the app is closed
KEPT = 10  # five songs (each has its stems and its dry vocal), about 100 MB a song


def _file_key(y: np.ndarray, sr: int) -> str:
    return hashlib.sha1(f"1-{sr}-".encode() + np.ascontiguousarray(y).tobytes()).hexdigest()[:20]


def stems_dir() -> str:
    return os.path.join(settings.config_dir(), "stems")


def _keep(key: str, stems: dict[str, np.ndarray], sr: int) -> None:
    """Save stems as FLAC and forget the songs used longest ago. Never fatal: it is only a shortcut."""
    import soundfile as sf

    try:
        os.makedirs(stems_dir(), exist_ok=True)
        for name, v in stems.items():
            x, peak = _pack(v)
            path = os.path.join(stems_dir(), f"{key}.{name}.flac")
            with sf.SoundFile(path + ".part", "w", sr, 2, "PCM_16", format="FLAC") as f:
                f.comment = repr(peak)
                f.write(x.T)
            os.replace(path + ".part", path)
        songs: dict[str, float] = {}
        for p in glob.glob(os.path.join(glob.escape(stems_dir()), "*.flac")):
            k = os.path.basename(p).split(".")[0]
            songs[k] = max(songs.get(k, 0), os.path.getmtime(p))
        for k in sorted((k for k in songs if k != key), key=songs.get, reverse=True)[KEPT - 1 :]:
            for p in glob.glob(os.path.join(glob.escape(stems_dir()), f"{k}.*")):
                os.remove(p)
    except (OSError, RuntimeError):
        pass


def _recall(key: str, names: tuple[str, ...], n: int) -> dict[str, np.ndarray] | None:
    import soundfile as sf

    out = {}
    try:
        for name in names:
            path = os.path.join(stems_dir(), f"{key}.{name}.flac")
            if not os.path.isfile(path):
                return None
            with sf.SoundFile(path) as f:
                out[name] = _unpack(f.read(dtype="int16", always_2d=True).T, float(f.comment))
            if out[name].shape != (2, n):
                return None
            os.utime(path)
    except (OSError, RuntimeError, ValueError):
        return None
    return out


_CACHE: OrderedDict = OrderedDict()  # the last two songs' stems, so tweaking a remix is quick


# ---------------------------------------------------------------- neural (MDX-Net)

NEURAL_SR = 44100
# model: (n_fft, frequency bins, frames, output gain)
_MDX = {"vocals": (7680, 3072, 256, 1.021), "drums": (4096, 2048, 128, 1.035), "bass": (16384, 2048, 256, 1.035),
        "dry": (6144, 3072, 512, 1.035)}


def _mdx(y: np.ndarray, name: str, say, what: str = "") -> np.ndarray:
    """Run one MDX-Net over the song in overlapping windows (cross-faded, so no seams)."""
    n_fft, dim_f, dim_t, gain = _MDX[name]
    hop, trim = 1024, n_fft // 2
    sess = models.session(name, say)
    size = hop * (dim_t - 1)
    usable = size - 2 * trim
    step = usable - 8192  # neighbours overlap a little and cross-fade
    n = y.shape[1]
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    norm = np.zeros(size + n_fft, dtype=np.float32)
    for t in range(dim_t):
        norm[t * hop : t * hop + n_fft] += win ** 2
    fade = np.ones(usable, dtype=np.float32)
    ov = usable - step
    fade[:ov] = np.linspace(0, 1, ov + 2)[1:-1]
    fade[-ov:] = fade[:ov][::-1]
    pad = np.pad(y, ((0, 0), (trim + ov, size + usable)))
    out = np.zeros((2, n + ov + size + usable), dtype=np.float32)
    weight = np.zeros(out.shape[1], dtype=np.float32)
    starts = range(0, n + ov, step)
    idx = np.arange(dim_t)[:, None] * hop + np.arange(n_fft)[None, :]
    shown = -1
    for i, s0 in enumerate(starts):
        if (q := i * 20 // len(starts)) != shown:
            shown = q
            say(f"{what or 'isolating the ' + name}: {q * 5}%")
        chunk = pad[:, s0 : s0 + size]
        framed = np.pad(chunk, ((0, 0), (trim, trim)), mode="reflect")[:, idx] * win  # 2, T, n_fft
        X = sfft.rfft(framed, axis=-1, workers=-1)[:, :, :dim_f].transpose(0, 2, 1)
        inp = np.stack([X[0].real, X[0].imag, X[1].real, X[1].imag])[None].astype(np.float32)
        o = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
        Y = np.zeros((2, dim_t, n_fft // 2 + 1), dtype=np.complex64)
        Y[0, :, :dim_f] = (o[0] + 1j * o[1]).T
        Y[1, :, :dim_f] = (o[2] + 1j * o[3]).T
        frames = sfft.irfft(Y, n=n_fft, axis=-1, workers=-1) * win
        rec = np.zeros((2, size + n_fft), dtype=np.float32)
        for t in range(dim_t):
            rec[:, t * hop : t * hop + n_fft] += frames[:, t]
        rec = (rec / np.maximum(norm, 1e-8))[:, trim : trim + size][:, trim : trim + usable]
        out[:, s0 : s0 + usable] += rec * fade
        weight[s0 : s0 + usable] += fade
    return (out / np.maximum(weight, 1e-6))[:, ov : ov + n] * gain


def dry_vocal(v: np.ndarray, sr: int, say=lambda m: None) -> np.ndarray | None:
    """The voice without the echo of the room it was recorded or mixed in, or None if unavailable.

    Records often have seconds of reverb baked into the singing. Under a new beat that reads as a
    singer at the far end of a hall; remixers start from the dry studio vocal, so get close to one.
    """
    if not models.runtime_available() or np.abs(v).max() < 1e-3:
        return None
    key = f"dry-{sr}-{hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest()}"
    if key not in _DRY and (saved := _recall(_file_key(v, sr), ("dry",), v.shape[1])):
        _DRY[key] = saved["dry"]
    if key not in _DRY:
        try:
            src = v if sr == NEURAL_SR else librosa.resample(v, orig_sr=sr, target_sr=NEURAL_SR)
            peak = float(np.abs(src).max())
            room = _mdx(src / peak, "dry", say, "bringing the singer closer (removing room echo)") * peak
            if sr != NEURAL_SR:
                room = librosa.util.fix_length(librosa.resample(room, orig_sr=NEURAL_SR, target_sr=sr), size=v.shape[1])
        except Exception as e:
            say(f"could not remove the room echo ({e})")
            return None
        _DRY[key] = (v - room).astype(np.float32)
        _keep(_file_key(v, sr), {"dry": _DRY[key]}, sr)
        while len(_DRY) > 2:
            _DRY.popitem(last=False)
    return _DRY[key].copy()


_DRY: OrderedDict = OrderedDict()


def _separate_neural(y: np.ndarray, sr: int, say) -> dict[str, np.ndarray]:
    src = y if sr == NEURAL_SR else librosa.resample(y, orig_sr=sr, target_sr=NEURAL_SR)
    peak = float(np.abs(src).max()) or 1.0
    src = src / peak
    vocals = _mdx(src, "vocals", say)
    backing = src - vocals
    drums = _mdx(backing, "drums", say)
    bass = _mdx(backing, "bass", say)
    out = {"vocals": vocals, "drums": drums, "bass": bass, "other": backing - drums - bass}
    if sr != NEURAL_SR:
        out = {k: librosa.util.fix_length(librosa.resample(v, orig_sr=NEURAL_SR, target_sr=sr), size=y.shape[1]) for k, v in out.items()}
    return {k: (v * peak).astype(np.float32) for k, v in out.items()}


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
