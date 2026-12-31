"""what the drop is made of: the synth/band part alone in a drop: how many notes, where they fall in the bar, how alike the bars are, how wide a range it fills, and whether it was heard earlier in the song"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore"); sr=22050
for x in sys.argv[1:]:
    n,bpm,a,b=x.split("@"); bpm,a,b=float(bpm),float(a),float(b); d=np.load(f"learn/{n}.npz"); y=d["other"]; q=60/bpm; bar=4*q
    on=librosa.onset.onset_strength(y=d["drums"]+d["bass"],sr=sr,hop_length=256); t=np.arange(len(on))*256/sr; ph=max(np.arange(0,q,0.01),key=lambda p:np.interp(np.arange(p,t[-1],q),t,on).sum())
    a=ph+round((a-ph)/bar)*bar; N=int((b-a)/bar+.3); C=np.abs(librosa.cqt(y,sr=sr,hop_length=512,fmin=65.4,n_bins=72)); tc=np.arange(C.shape[1])*512/sr
    G=lambda b0:np.stack([C[:,(tc>=b0+i*bar/16)&(tc<b0+(i+1)*bar/16)].mean(1) for i in range(16)]).T; nz=lambda g:(lambda z:z/np.linalg.norm(z))(np.log1p(20*g)-np.log1p(20*g).mean())
    D=[nz(G(a+i*bar)) for i in range(N)]; s4=np.mean([np.sum(D[i]*D[i-4]) for i in range(4,N)]) if N>4 else 0
    o=librosa.onset.onset_strength(y=y,sr=sr,hop_length=256); prof=np.array([np.mean([np.interp(a+(k+j/16)*bar,t,np.maximum.reduce([o,np.roll(o,-2),np.roll(o,2)])) for k in range(N)]) for j in range(16)]); prof/=prof.max()
    pat="".join("X" if p>.7 else "x" if p>.45 else "." for p in prof)
    e=[65,130,260,520,1040,2080,4160]; f=librosa.cqt_frequencies(72,fmin=65.4); P=(C[:,(tc>=a)&(tc<b)]**2).mean(1); o8=[10*np.log10(P[(f>=l*.97)&(f<h*.97)].sum()/P.sum()) for l,h in zip(e,e[1:])]
    db=lambda k:10*np.log10(np.mean(d[k][int(a*sr):int(b*sr)]**2)); m=sum(d[k] for k in d.files)[int(a*sr):int(b*sr)]; T=10*np.log10(np.mean(m**2))
    early=[]; p=ph
    while p+4*bar<a-1:
        early.append((max(np.mean([np.sum(D[(i+s)%4 if N>=4 else i%N]*nz(G(p+i*bar))) for i in range(4)]) for s in range(1)),p)); p+=bar
    best=max(early) if early else (0,0)
    print(f"{n:10} {int(a//60)}:{a%60:04.1f} {N} bars | against the whole: synth {db('other')-T:5.1f} voice {db('vocals')-T:5.1f} drums {db('drums')-T:5.1f} bass {db('bass')-T:5.1f} | hits {pat} | alike 4 bars ago {s4:.2f} | octaves {' '.join(f'{v:4.0f}' for v in o8)} | heard before: {best[0]:.2f} at {int(best[1]//60)}:{best[1]%60:02.0f}")
