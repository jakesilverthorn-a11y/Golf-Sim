"""One drop of a finished mix against 101 professional ones, without taking anything apart: what sticks out?
card.py MIX.mp3 SECOND_OF_THE_DROP BPM [more triples]     * outside what 8 in 10 pros do, . outside the middle half
The pros' figures are in pros.json (two DJ sets: a country EDM one and Two Friends' Big Bootie 15). Only figures, no music."""
import sys, os, json, subprocess, numpy as np, librosa
from scipy.signal import butter, sosfilt
sr = 22050
db = lambda y: 10 * np.log10(np.mean(y**2) + 1e-11)


def band(x, lo, hi):
    for f, kind in ((lo, "highpass"), (hi, "lowpass")):
        if f:
            x = sosfilt(butter(4, f, kind, fs=sr, output="sos"), x)
    return x


def read(f, start, length):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(length), "-i", f, "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.astype(float)


def likeness(x, t, q, bars=16):
    """Do the notes of a bar come back 2, 4 and 8 bars later? 1 = the same, 0 = no more than any two bars of the song."""
    y = x[int(t * sr) : int((t + 4 * bars * q) * sr)]
    S, f = np.abs(librosa.stft(y, n_fft=8192, hop_length=512)), librosa.fft_frequencies(sr=sr, n_fft=8192)
    use = (f > 60) & (f < 1200)
    note = 12 * np.log2(f[use] / 440) + 69
    W = S[use] ** 0.7 * (np.abs(note - np.round(note)) < 0.35)[:, None]
    C = np.array([W[np.round(note).astype(int) % 12 == p].sum(0) for p in range(12)])
    K = np.array([[C[:, int((b * 4 + h) * q * sr / 512) : int((b * 4 + h + 2) * q * sr / 512) + 1].mean(1) for h in (0, 2)] for b in range(bars)])
    K /= np.linalg.norm(K, axis=2, keepdims=True) + 1e-9
    K -= K.reshape(-1, 12).mean(0)
    same = lambda a, b: (K[a] * K[b]).sum() / (np.linalg.norm(K[a]) * np.linalg.norm(K[b]) + 1e-9)
    return {f"notes like {k} bars before": float(np.mean([same(b, b - k) for b in range(k, bars)])) for k in (2, 4, 8)}


def measure(st, t, bpm):
    """st: stereo; t: the drop's first beat in it. Sixteenths are numbered 1 e & a; levels are medians over seven bars."""
    q, x, out = 60 / bpm, st.mean(0), {}
    cut = lambda z, a, b: z[int(max(0, t + a * q) * sr) : int((t + b * q) * sr)]
    steps = lambda z: np.array([db(cut(z, i / 4, (i + 1) / 4)) for i in range(112)]).reshape(-1, 4)
    whole, low, mid, air = db(cut(x, 0, 32)), band(x, None, 110), band(x, 300, 5000), band(x, 6000, None)
    L = steps(low)
    out["bass: emptiest sixteenth of a beat"] = np.median(L.min(1) - L.max(1))
    out["bass: sixteenths 12 dB or more down (%)"] = np.mean(L < np.percentile(L, 95) - 12) * 100
    for name, z, which in (("mid", mid, "&a"), ("air", air, "e&a")):
        m = np.median(steps(z), 0)
        out.update({f"{name}: {c} against the beat": m["1e&a".index(c)] - m[0] for c in which})
    for a, b in ((30, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)):
        out[f"tone: {a}-{b} Hz"] = db(cut(band(x, a, b), 0, 32)) - whole
    side = cut(st[0] - st[1], 0, 32) / 2
    for a, b in ((None, 150), (200, 1000), (1000, 5000), (5000, 10000)):
        out[f"width: {a or 0}-{b} Hz"] = db(band(side, a, b)) - db(cut(band(x, a, b), 0, 32))
    out["peak to average"] = 20 * np.log10(np.percentile(abs(cut(x, 0, 32)), 99.95)) - whole
    if t >= 32 * q:
        for name, z in (("everything", x), ("bass", low), ("middle", mid), ("air", air)):
            here = db(cut(z, 0, 32))
            out.update({f"before it, {name}: bars 8-5": db(cut(z, -32, -16)) - here, f"before it, {name}: bars 4-3": db(cut(z, -16, -8)) - here, f"before it, {name}: bars 2-1": db(cut(z, -8, 0)) - here})
    if len(x) / sr >= t + 64 * q:
        out.update(likeness(x, t, q))
    return {k: round(float(v), 2) for k, v in out.items()}


def drop(f, t, bpm):
    start = max(0, t - 34 * 60 / bpm)
    return measure(read(f, start, t - start + 66 * 60 / bpm), t - start, bpm)


if __name__ == "__main__":
    pros = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pros.json")))
    A = sys.argv[1:]
    ours = [drop(f, float(t), float(b)) for f, t, b in zip(A[::3], A[1::3], A[2::3])]
    print(" " * 42 + "  10%   25%   mid   75%   90% | " + " ".join(os.path.basename(f)[:11].rjust(12) for f in A[::3]))
    for k, p in pros.items():
        mark = lambda v: "*" if not p[0] <= v <= p[4] else "." if not p[1] <= v <= p[3] else " "
        print(k.ljust(42) + " ".join(f"{v:5.1f}" for v in p) + " | " + " ".join(f"{o[k]:11.1f}{mark(o[k])}" if k in o else " " * 12 for o in ours))
