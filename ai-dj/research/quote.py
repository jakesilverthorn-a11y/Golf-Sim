"""does a drop's tune come from the original song? slides the band of a passage over the original (its band and its singer apart), at every speed and key asked for
quote.py ORIGINAL REMIX@BPM@FROM@TO SPEEDS LOW HIGH [OTHER_SONG ...]   the other songs say how good a match luck gives"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore"); sr=22050; H=1024
def tune(y):  # what moves, note by note, C4 to C7; held chords taken out
    C=np.abs(librosa.cqt(y,sr=sr,hop_length=H,fmin=261.6,n_bins=36,bins_per_octave=12)); L=np.log1p(30*C/(np.percentile(C,99)+1e-9)); k=np.ones(65)/65
    L-=np.stack([np.convolve(r,k,"same") for r in L]); return np.maximum(L,0)
def fold(L): return L.reshape(3,12,-1).sum(0)
def best(a,o,sp,keys):
    r=[]; n=a.shape[1]
    for s in sp:
        idx=np.arange(0,o.shape[1]-1,s); O=np.stack([np.interp(idx,np.arange(o.shape[1]),x) for x in o]); e=np.sqrt(np.convolve((O**2).sum(0),np.ones(n),"valid"))+1e-6
        for k in keys:
            q=np.roll(a,-k,0); c=sum(np.correlate(O[i],q[i],"valid") for i in range(12))/(e*np.linalg.norm(q)); c[e<.25*np.median(e)]=0; j=int(np.argmax(c)); r.append((float(c[j]),s,k,j*s*H/sr))
    return max(r)
o,x,sp,lo,hi=sys.argv[1:6]; n,bpm,a,b=x.split("@"); a,b=float(a),float(b); sp=[float(v) for v in sp.split(",")]; keys=range(int(lo),int(hi)+1); d=np.load(f"learn/{n}.npz"); L=4*4*60/float(bpm)
src={k:fold(tune(np.load(f"learn/{o}.npz")[k])) for k in ("other","vocals")}; luck=[fold(tune(np.load(f"learn/{z}.npz")[k])) for z in sys.argv[6:] for k in ("other","vocals")]
for part in ("other","vocals"):
    D=fold(tune(d[part])); t=a
    while t+L<=b+1:
        q=D[:,int(t*sr/H):int((t+L)*sr/H)]; w=[best(q,l,sp,range(-6,6)) for l in luck]; s=" | ".join(f"{k}: {v[0]:.2f} at {int(v[3]//60)}:{v[3]%60:04.1f} (x{v[1]:g}, {v[2]:+d})" for k,v in ((k,best(q,S,sp,keys)) for k,S in src.items()))
        print(f"{n} {int(t//60)}:{t%60:04.1f} its {part:6} against {o} {s} | luck {max([v[0] for v in w] or [0]):.2f}",flush=True); t+=L
