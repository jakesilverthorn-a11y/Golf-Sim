"""How far a remix is and how long it still takes, worked out from the messages it sends.

Every computer is different, so the time each stage took is remembered and used next time.
"""

from __future__ import annotations

import json
import os
import re
import time

from . import settings


class Cancelled(BaseException):
    """The user pressed Cancel. Not an Exception: the many "carry on without it" handlers must not catch it."""


# stage: (what its messages start with, seconds it takes per minute of song before anything is known)
STAGES = {
    "analyse": (("analysing tempo",), 5.0),
    "vocals": (("isolating the vocals", "separating vocals"), 32.0),
    "drums": (("isolating the drums",), 14.0),
    "bass": (("isolating the bass",), 20.0),
    "chords": (("reading the chords",), 2.0),
    "dry": (("bringing the singer closer",), 32.0),
    "grid": (("listening for the instruments", "moving the whole song", "time-stretching"), 8.0),
    "words": (("nudging", "finding the chorus"), 5.0),
    "parts": (("finding the tune", "building the DJ", "playing", "applying the genre"), 14.0),
    "master": (("mastering",), 5.0),
}
SPLIT = ("vocals", "drums", "bass", "dry", "words")  # done ahead of time once a song is prepared
PREPARE = ("vocals", "drums", "bass", "dry", "words")


def _path() -> str:
    return os.path.join(settings.config_dir(), "timing.json")


def _known() -> dict[str, float]:
    try:
        with open(_path(), encoding="utf-8") as f:
            return {k: float(v) for k, v in json.load(f).items() if k in STAGES and 0.1 < float(v) < 2000}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


class Tracker:
    def __init__(self, song_seconds: float, stages=tuple(STAGES), clock=time.monotonic):
        known = _known()
        self.minutes = max(0.25, song_seconds / 60)
        self.expect = {k: known.get(k, STAGES[k][1]) * self.minutes for k in STAGES if k in stages}
        self.clock, self.t0 = clock, clock()
        self.stage, self.since, self.part = None, self.t0, 0.0
        self.took: dict[str, float] = {}
        self.best = 0.0

    def hear(self, message: str) -> None:
        for k, (starts, _) in STAGES.items():
            if message.startswith(starts):
                if k != self.stage:
                    self._close()
                    self.stage, self.since, self.part = k, self.clock(), 0.0
                if m := re.search(r"(\d+)%", message):
                    self.part = int(m[1]) / 100
                return

    def _close(self) -> None:
        if self.stage:
            self.took[self.stage] = self.took.get(self.stage, 0.0) + self.clock() - self.since

    def state(self) -> dict:
        """{"progress": 0..1, "left": seconds}"""
        now, order = self.clock(), list(STAGES)
        at = order.index(self.stage) if self.stage else -1
        left = sum(s for k, s in self.expect.items() if order.index(k) > at)
        if self.stage:
            spent, whole = now - self.since, self.expect.get(self.stage, STAGES[self.stage][1] * self.minutes)
            if self.part > 0.08:  # the stage says how far it is: trust that over the guess
                whole = spent / self.part if self.part < 1 else spent
            left += max(whole - spent, 0.05 * whole)
        done = now - self.t0
        self.best = max(self.best, min(0.99, done / (done + left + 1e-6)))
        return {"progress": round(self.best, 3), "left": round(left)}

    def finish(self) -> None:
        """Remember how long every stage took on this computer."""
        self._close()
        self.stage = None
        known = _known()
        for k, s in self.took.items():
            if s < 1.0:  # remembered from last time, not worked out
                continue
            now = s / self.minutes
            known[k] = 0.5 * known[k] + 0.5 * now if k in known else now
        try:
            os.makedirs(settings.config_dir(), exist_ok=True)
            with open(_path(), "w", encoding="utf-8") as f:
                json.dump({k: round(v, 2) for k, v in known.items()}, f)
        except OSError:
            pass


class Mistake(ValueError):
    """Something the user typed can't be used. The message is a full sentence for them."""


def times(text) -> list[float]:
    """Clock times someone typed, in seconds: "0:45, 1:46", "45 106" or [45, 106]."""
    if not text:
        return []
    if isinstance(text, (list, tuple)):
        return sorted(float(t) for t in text)
    out = []
    for word in str(text).replace(",", " ").replace(";", " ").replace(" and ", " ").split():
        parts = word.split(":")
        try:
            values = [float(x) for x in parts]
        except ValueError:
            values = [-1.0]
        if len(values) > 3 or min(values) < 0 or not all(v < 1e6 for v in values):
            raise Mistake(f"'{word}' is not a time. Write when the chorus starts like 1:05.")
        out.append(sum(v * 60 ** i for i, v in enumerate(reversed(values))))
    return sorted(out)
