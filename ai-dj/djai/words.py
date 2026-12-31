"""The words of the song, and which of them are the hook.

A chorus is the part whose words keep coming back, and it usually sings the title. Sound alone cannot
tell a returning chorus from a returning verse line, so the vocal stem is written down first.
"""

from __future__ import annotations

import os
import re

import numpy as np

from .models import models_dir, runtime_available

RATE = 16000
MODEL, REVISION = "Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
APART = 12.0  # seconds: the same words sooner than this are one line sung over, not a return
SMALL = set("a an the i im you your youre me my we it its is of and or in on to for at be so oh yeah no not "
            "feat ft remix mix original official video audio lyrics lyric live version edit remastered".split())

Word = tuple[float, float, str]  # start, end, text


def _clean(text: str) -> str:
    return re.sub(r"[^\w]", "", text.lower().replace("'", "").replace("’", "")).replace("_", "")


def listen(vocals: np.ndarray, sr: int, say=lambda m: None) -> list[Word]:
    """What is sung and when, from a vocal stem. Empty when there is no transcriber or no network."""
    if not runtime_available():
        return []
    try:
        from faster_whisper import WhisperModel
        import librosa

        try:
            net = WhisperModel(MODEL, device="cpu", compute_type="int8", download_root=os.path.join(models_dir(), "words"),
                               revision=REVISION)
        except TypeError:  # older releases cannot pin
            net = WhisperModel(MODEL, device="cpu", compute_type="int8", download_root=os.path.join(models_dir(), "words"))
        y = librosa.resample(vocals.mean(axis=0), orig_sr=sr, target_sr=RATE).astype(np.float32)
        y /= np.abs(y).max() + 1e-9
        # No speech filter: it takes loud, layered singing for noise. Over seven songs it left 59% of the singing with words, 92% without it.
        found, _ = net.transcribe(y, word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        return really_sung([(float(w.start), float(w.end), w.word.strip()) for s in found for w in (s.words or [])], y, RATE)
    except Exception as e:  # a remix without the words is better than no remix
        say(f"couldn't write down the words ({type(e).__name__}); finding the chorus by sound")
        return []


def really_sung(words: list[Word], y: np.ndarray, rate: int) -> list[Word]:
    """Without the words that were made up where nobody sings (a transcriber left in silence tends to say something)."""
    h = rate // 10
    n = len(y) // h
    if not n:
        return []
    level = 10 * np.log10(np.mean(np.square(y[: n * h].reshape(n, h)), axis=1) + 1e-12)
    there = level > np.percentile(level, 95) - 30
    return [w for w in words if there[max(0, int(w[0] * 10) - 1) : int(w[1] * 10) + 2].any()]


def title_words(title: str) -> set[str]:
    """The words of a title worth listening for; of "Artist - Title (Remix)", only the title."""
    title = os.path.splitext(title)[0] if re.search(r"\.\w{2,4}$", title) else title
    title = re.sub(r"[(\[].*?[)\]]", " ", title.replace("_", " "))
    title = re.split(r"\s[-–]\s", title)[-1]
    found = [_clean(w) for w in title.split()]
    return {w for w in found if w and not w.isdigit() and w not in SMALL}


def returning(words: list[Word], title: str = "") -> np.ndarray:
    """For every word, how much of a hook it is: how many more times its line is sung, plus the title."""
    text = [_clean(w[2]) for w in words]
    at = [w[0] for w in words]
    score = np.zeros(len(text))
    for size in (3, 4, 5, 6):
        places: dict[tuple, list[int]] = {}
        for i in range(len(text) - size + 1):
            if at[i + size - 1] - at[i] < APART and len(set(text[i : i + size])) > 1:
                places.setdefault(tuple(text[i : i + size]), []).append(i)
        for found in places.values():
            times, last = 0, -APART
            for i in found:
                if at[i] - last >= APART:
                    times, last = times + 1, at[i]
            for i in found if times > 1 else ():
                score[i : i + size] = np.maximum(score[i : i + size], min(times - 1, 4))
    wanted = title_words(title)
    if wanted:
        need, span = min(2, len(wanted)), len(wanted) + 3
        for i, w in enumerate(text):
            near = [j for j in range(i, min(i + span, len(text))) if text[j] in wanted]
            if w in wanted and len({text[j] for j in near}) >= need:
                score[near[0] : near[-1] + 1] += 1
    return score


def hook(words: list[Word], bars: list[np.ndarray], title: str = "") -> np.ndarray | None:
    """How much of a hook every bar sings, 0 to 1, or None when the words say nothing either way."""
    if len(words) < 20:
        return None
    score = returning(words, title)
    out = np.zeros(len(bars))
    for (start, end, _), s in zip(words, score):
        for i, b in enumerate(bars):  # a word on the last beat is the pick-up of the bar it leads into ("you're HOT")
            pickup = 0.3 * (b[-1] - b[0])
            if b[0] - pickup <= start < b[-1] - pickup:
                out[i] = max(out[i], s)
    return out / out.max() if out.max() > 0 else None
