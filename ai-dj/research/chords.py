"""the chord of every bar, read from the band and the bass
chords.py NAME@BPM@FROM@TO ...   give the same sung passage of an original and its remix to see what was changed"""
import sys,os,numpy as np,librosa,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from djai.analysis import _bar_chords,_estimate_key
sr=22050; H=512; N="C C# D Eb E F F# G Ab A Bb B".split()
for x in sys.argv[1:]:
    n,bpm,a,b=x.split("@"); bpm,a,b=float(bpm),float(a),float(b); d=np.load(f"learn/{n}.npz"); bar=240/bpm; whole=librosa.feature.chroma_cqt(y=d["other"][:150*sr],sr=sr,hop_length=2048); root,mode=_estimate_key(whole)
    A=max(0,a-.1); cut=lambda k:d[k][int(A*sr):int((b+bar)*sr)]; on=librosa.onset.onset_strength(y=sum(cut(k) for k in ("drums","bass","other")),sr=sr,hop_length=256); t=np.arange(len(on))*256/sr
    ph=max(np.arange(0,bar/4,.01),key=lambda p:np.interp(np.arange(p,t[-1],bar/4),t,on).sum()); ph-=bar/4*(ph>bar/5); C=librosa.feature.chroma_cqt(y=cut("other"),sr=sr,hop_length=H); B=librosa.feature.chroma_cqt(y=cut("bass"),sr=sr,hop_length=H,fmin=32.7,n_octaves=4); ft=np.arange(C.shape[1])*H/sr
    bars=[ph+a-A+np.arange(5)*bar/4+i*bar for i in range(int((b-a)/bar+.3))]; c=_bar_chords(C,ft,bars,root,mode,B); s=[N[k.root]+("m" if k.quality=="min" else "") for k in c]
    print(f"{n:8} {int(a//60)}:{a%60:04.1f} key {N[root]} {mode:5} | "+" | ".join(" ".join(f"{v:3}" for v in s[i:i+4]) for i in range(0,len(s),4)))
