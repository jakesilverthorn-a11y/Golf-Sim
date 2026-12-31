"""where in the original each two bars of a remix's singing come from, by the sound of the voice (no words): spectrogram match over tempo and pitch"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore")
o,r,bpm=sys.argv[1],sys.argv[2],float(sys.argv[3]); ratios=[float(x) for x in sys.argv[4].split(",")]; semis=range(int(sys.argv[5]),int(sys.argv[6])+1); sr=22050; H=1024
C=lambda y:np.log1p(200*np.abs(librosa.cqt(y,sr=sr,hop_length=512,fmin=librosa.note_to_hz("A2"),n_bins=60,bins_per_octave=12)))[:, ::2]
O,R=C(np.load(f"learn/{o}.npz")["vocals"]),C(np.load(f"learn/{r}.npz")["vocals"]); fps=sr/H
def norm(X): X=X-X.mean(0,keepdims=True); return X
O,R=norm(O),norm(R); d=np.load(f"learn/{r}.npz"); st={k:d[k] for k in d.files}; q=60/bpm
on=librosa.onset.onset_strength(y=st["drums"]+st["bass"],sr=sr,hop_length=256); t=np.arange(len(on))*256/sr
ph=max(np.arange(0,q,0.01),key=lambda p:np.interp(np.arange(p,t[-1],q),t,on).sum()); step=q*8
from scipy.signal import fftconvolve
best={}
def match(seg,X):  # normalised correlation of seg slid along X
    n=seg.shape[1]; num=sum(fftconvolve(X[k],seg[k,::-1],mode="valid") for k in range(len(seg))); e=np.convolve((X**2).sum(0),np.ones(n),mode="valid"); return num/np.sqrt(e*(seg**2).sum()+1e-9)
bank={}
for ra in ratios:
    L=int(O.shape[1]/ra); x=np.arange(L)*ra; Y=np.stack([np.interp(x,np.arange(O.shape[1]),O[k]) for k in range(60)])
    for s in semis:
        Z=np.roll(Y,s,axis=0); (Z[:s] if s>0 else Z[s:] if s<0 else Z[:0])[:]=0; bank[ra,s]=Z
segs=[]; a=ph
while (a+step)*fps<R.shape[1]: segs.append(a); a+=step
lev=lambda x,a:10*np.log10(np.mean(x[int(a*sr):int((a+step)*sr)]**2)+1e-9); mix=sum(st.values()); top=np.percentile([lev(mix,a) for a in segs],95)
import collections; votes=collections.Counter(); rows=[]
for a in segs:
    seg=R[:,int(a*fps):int((a+step)*fps)]
    if lev(st["vocals"],a)-top<-24: rows.append((a,None)); continue
    c=[]
    for k,Z in bank.items(): m=match(seg,Z); i=int(m.argmax()); c.append((float(m[i]),k,i*k[0]/fps))
    rows.append((a,max(c))); 
    if max(c)[0]>0.6: votes[max(c)[1]]+=1
print(f"{r} from {o}: singer's speed and pitch, most common:",votes.most_common(3)); prev=None
for i,(a,m) in enumerate(rows):
    c=lambda k:"  .  " if lev(st[k],a)-top<-28 else f"{lev(st[k],a)-top:5.0f}"
    src="" if m is None else f"{int(m[2]//60)}:{m[2]%60:04.1f} sure {m[0]:.2f} x{m[1][0]:.2f} {m[1][1]:+d}"
    print(f"{i*2:4d} {int(a//60)}:{a%60:04.1f} {lev(mix,a)-top:5.1f} |"+" ".join(c(k) for k in ("vocals","drums","bass","other"))+" | "+src)
