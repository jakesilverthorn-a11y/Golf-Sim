"""Builds djai/samples: one note every few semitones of each acoustic instrument, from the MuseScore General SoundFont
(MIT; see djai/samples/LICENSE.txt). Only needed to change the set:
    apt-get install fluidsynth musescore-general-soundfont && python packaging/make_samples.py
"""

import json
import os
import struct
import subprocess
import tempfile

import numpy as np
import soundfile as sf

FONT = "/usr/share/sounds/sf3/MuseScore_General_Full.sf3"
OUT = os.path.join(os.path.dirname(__file__), "..", "djai", "samples")
SR = 44100
# name: (General MIDI program, lowest note, highest note, step, seconds held, slow attack, rings on after it is struck)
SET = {
    "piano": (0, 33, 96, 4, 3.5, False, True), "rhodes": (4, 36, 92, 5, 2.6, False, True), "vibes": (11, 53, 96, 5, 2.6, False, True),
    "marimba": (12, 45, 96, 5, 1.2, False, True), "kalimba": (108, 48, 96, 5, 1.4, False, True), "steelpan": (114, 48, 96, 5, 1.4, False, True),
    "accordion": (21, 45, 88, 5, 1.8, False, False), "harmonica": (22, 52, 92, 5, 1.8, False, False), "steelguitar": (25, 38, 86, 4, 2.4, False, True),
    "cleanguitar": (27, 38, 86, 4, 2.2, False, True), "mutedguitar": (28, 40, 84, 4, 0.6, False, True), "distguitar": (30, 33, 80, 4, 2.0, False, False),
    "upright": (32, 26, 55, 4, 1.6, False, True), "violin": (40, 53, 96, 4, 2.0, True, False), "strings": (48, 36, 96, 5, 2.4, True, False),
    "choir": (52, 41, 86, 5, 2.4, True, False), "orchhit": (55, 45, 80, 5, 0.9, False, True), "trumpet": (56, 52, 90, 4, 1.8, False, False),
    "brass": (61, 38, 86, 4, 1.8, False, False), "sax": (66, 42, 84, 4, 1.8, False, False), "flute": (73, 58, 98, 5, 1.8, True, False),
    "banjo": (105, 46, 90, 4, 1.4, False, True), "sitar": (104, 44, 86, 5, 1.8, False, True),
}


PERCUSSION = [41, 45, 48, 50, 56, 60, 61, 62, 63, 64, 65, 66, 54, 67, 68]  # General MIDI: toms, cowbell, bongos, congas, timbales, tambourine, agogo


def _midi(events, program, channel=0):
    def var(n):
        out = [n & 127]
        while n := n >> 7:
            out.append((n & 127) | 128)
        return bytes(reversed(out))
    body, last = bytes([0, 0xC0 | channel, program]), 0
    for t, on, note in sorted(events):
        body += var(t - last) + bytes([(0x90 if on else 0x80) | channel, note, 108])
        last = t
    body += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body)) + body


def cents_off(x, note):
    """How sharp a recorded note is, judged on its first three overtones together."""
    x = x[int(0.05 * SR) : int(0.55 * SR)]
    size = 1 << 19
    spec, hz = np.abs(np.fft.rfft(x * np.hanning(len(x)), size)), np.fft.rfftfreq(size, 1 / SR)
    f, c = 440 * 2 ** ((note - 69) / 12), np.linspace(-60, 60, 241)
    return float(c[np.argmax(sum(np.sqrt(np.interp(f * k * 2 ** (c / 1200), hz, spec)) for k in (1, 2, 3)))])


def main():
    index = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (program, low, high, step, hold, slow, rings) in {**SET, "percussion": (0, 0, 0, 1, 0.7, False, True)}.items():
            notes, gap = PERCUSSION if name == "percussion" else list(range(low, high + 1, step)), hold + 1.5
            tick = lambda s: int(round(s * 960))  # noqa: E731 - 480 to the beat at 120 a minute
            mid, wav = os.path.join(tmp, "a.mid"), os.path.join(tmp, "a.wav")
            with open(mid, "wb") as f:
                f.write(_midi([e for i, n in enumerate(notes) for e in ((tick(i * gap), 1, n), (tick(i * gap + hold + 0.3), 0, n))], program, 9 if name == "percussion" else 0))
            subprocess.run(["fluidsynth", "-ni", "-R", "0", "-C", "0", "-g", "0.5", "-r", str(SR), "-F", wav, FONT, mid], check=True, capture_output=True)
            y = sf.read(wav, dtype="float32")[0].mean(1)
            slot = int(hold * SR)
            cut = []
            for i in range(len(notes)):
                x = y[int(i * gap * SR) : int((i + 1) * gap * SR)]
                e = np.abs(x)
                at = max(0, int(np.argmax(e > e.max() * (0.18 if slow else 0.02))) - int(0.003 * SR))
                x = np.pad(x, (0, slot + at))[at : at + slot]
                x[:88] *= np.linspace(0, 1, 88)
                x[-2205:] *= np.linspace(1, 0, 2205) if rings else 1.0
                early = x[: int(0.35 * SR)]
                cut.append(x * 0.12 / (np.sqrt(np.mean(early**2)) + 1e-9))  # every note as loud as the next
            all_ = np.concatenate(cut)
            scale = min(1.0, 0.95 / np.abs(all_).max())
            with sf.SoundFile(os.path.join(OUT, f"{name}.ogg"), "w", SR, 1, format="OGG", subtype="VORBIS", compression_level=0.5) as f:
                for i in range(0, len(all_), 4096):  # libsndfile crashes on long Vorbis writes
                    f.write(all_[i : i + 4096] * scale)
            index[name] = {"notes": notes, "slot": slot, "cents": [0 if name in ("percussion", "orchhit") else round(cents_off(x, n)) for x, n in zip(cut, notes)], "scale": round(float(scale), 5), "rings": rings}
            print(name, len(notes), os.path.getsize(os.path.join(OUT, f"{name}.ogg")) // 1024, "KB")
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
