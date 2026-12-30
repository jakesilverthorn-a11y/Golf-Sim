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
        found, _ = net.transcribe(y, word_timestamps=True, condition_on_previous_text=False, vad_filter=True)
        return [(float(w.start), float(w.end), w.word.strip()) for s in found for w in (s.words or [])]
    except Exception as e:  # a remix without the words is better than no remix
        say(f"couldn't write down the words ({type(e).__name__}); finding the chorus by sound")
        return []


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
        for i, b in enumerate(bars):  # a word belongs to the bar that holds its middle
            if b[0] <= (start + min(end, start + 1.0)) / 2 < b[-1]:
                out[i] = max(out[i], s)
    return out / out.max() if out.max() > 0 else None


def passages(words: list[Word], least: float = 6.0, apart: float = 20.0) -> list[tuple[float, float, float]]:
    """Long stretches that are sung twice, as (first time, second time, how much is the same, in words).

    A chorus is usually the longest thing a song says again. Lines are never sung, or heard by the
    transcriber, quite the same way twice, so a word may be missing or different here and there.
    """
    text, at = [_clean(w[2]) for w in words], np.array([w[0] for w in words])
    n = len(text)
    if n < 2 * least:
        return []
    weigh = [0.5 if w in SMALL else 1.0 for w in text]
    best, start = np.zeros((n + 1, n + 1)), np.empty((n + 1, n + 1), dtype=object)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if at[j - 1] - at[i - 1] < apart:
                continue
            same = text[i - 1] == text[j - 1] and text[i - 1] != ""
            ways = ((best[i - 1, j - 1] + (weigh[i - 1] if same else -0.7), start[i - 1, j - 1]),
                    (best[i - 1, j] - 0.7, start[i - 1, j]), (best[i, j - 1] - 0.7, start[i, j - 1]))
            score, begun = max(ways, key=lambda w: w[0])
            if score > 0:
                best[i, j] = score
                start[i, j] = begun if begun is not None else (i - 1, j - 1)
    ends: dict[tuple[int, int], float] = {}
    for i, j in zip(*np.where(best >= least)):
        ends[start[i, j]] = max(ends.get(start[i, j], 0.0), float(best[i, j]))
    return sorted(((float(at[i]), float(at[j]), s) for (i, j), s in ends.items()), key=lambda x: -x[2])
