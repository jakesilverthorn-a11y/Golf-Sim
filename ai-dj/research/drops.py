"""many drops side by side: how loud each part is in the bars before and in the drop, how bare the singing is before it, the rhythm of the band and bass in 16 steps, and how much alike the bars are
drops.py NAME@DROP@BPM ...   BPM 0 = find it.   Reads 32 s before and 24 s after"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore"); from scipy.signal import butter,sosfilt
sr=22050; H=256; dB=lambda x:10*np.log10(np.mean(x**2)+1e-9); on=lambda y:librosa.onset.onset_strength(y=y,sr=sr,hop_length=H)
lo=lambda y:dB(sosfilt(butter(4,120,fs=sr,output="sos"),y)); mu=lambda y:dB(sosfilt(butter(4,150,"highpass",fs=sr,output="sos"),y))
def tempo(o):
    o=o-o.mean(); fps=sr/H; F=np.abs(np.fft.rfft(o,8*len(o)))**2; ac=np.fft.irfft(F)[:int(fps*9)]; bp=np.arange(88,176,.05); return float(bp[np.argmax([sum(np.interp(k*60/b*fps,np.arange(len(ac)),ac) for k in (1,2,4,8,16)) for b in bp])])
R=[]
for x in sys.argv[1:]:
    n,t0,bpm=x.split("@"); t0,bpm=float(t0),float(bpm); d=np.load(f"learn/{n}.npz"); c=lambda k,a,b:d[k][int(max(0,a)*sr):int(b*sr)]; K=on(sosfilt(butter(4,140,fs=sr,output="sos"),c("drums",t0,t0+24))); O=on(c("drums",t0,t0+24)); bpm=bpm or tempo(K+O); q=60/bpm; bar=4*q; t=np.arange(len(K))*H/sr
    ph=max(np.arange(0,q,.005),key=lambda p:np.interp(np.arange(p,t[-1],q),t,K).sum()); s=t0+ph-(q if ph>q/2 else 0); P=("vocals","other","bass","drums"); w=lambda a,b:sum(c(k,a,b) for k in P); D=(s,s+8*bar); T=dB(w(*D)); lv=lambda a,b:[dB(c(k,a,b))-T for k in P]
    h=sr//2; m=lambda y:(y[:len(y)//h*h].reshape(-1,h)**2).mean(1); a=(max(0,s-32),s-4); v,b=m(c("vocals",*a)),m(sum(c(k,*a) for k in P[1:])); sung=10*np.log10(v+1e-9)>T-16; r=10*np.log10((b+1e-9)/(v+1e-9))[sung]; hi=lambda y:dB(sosfilt(butter(4,300,"highpass",fs=sr,output="sos"),y))
    def steps(y,N=8):
        o=on(y); m2=np.maximum.reduce([np.roll(o,j) for j in (-2,-1,0,1,2)]); g=np.array([[np.interp((i+j/16)*bar,np.arange(len(o))*H/sr,m2) for j in range(16)] for i in range(N)]); p=g.mean(0)-np.percentile(o,20); p/=p.max(); return "".join("X" if z>.7 else "x" if z>.4 else "." for z in p),np.mean([np.corrcoef(g[i],g[i-4])[0,1] for i in range(4,N)])
    so,ao=steps(c("other",s,s+8*bar)); sb,_=steps(sosfilt(butter(4,[40,400],"bandpass",fs=sr,output="sos"),c("bass",s,s+8*bar))); M=lambda a,b:c("other",a,b)+c("bass",a,b); low=[lo(M(s-8*bar,s-2*bar))-T,lo(M(*D))-T]; mus=[mu(M(s-8*bar,s-2*bar))-T,mu(M(*D))-T]; mid=sum(z!="." for i,z in enumerate(so) if i%2); L=lv(*D); E=lv(s-8*bar,s-2*bar); Z=lv(s-2*bar,s)
    R.append([bpm,*L,*E,np.median(r) if len(r) else np.nan,100*np.mean(r<-6) if len(r) else np.nan,hi(w(*D))-hi(w(s-8*bar,s-2*bar)),mid,ao,*low,*mus]); f=lambda z:" ".join(f"{u:4.0f}" for u in z)
    print(f"{n:9} {int(s//60)}:{s%60:04.1f} {bpm:5.1f} | drop voice band bass drums {f(L)} | bars 8-3 before {f(E)} | last 2 {f(Z)} | sung before: others {R[-1][9]:+5.1f} dB, bare {R[-1][10]:3.0f}% | above 300 Hz {R[-1][11]:+4.1f} | bass under 120 Hz {low[0]:4.0f} then {low[1]:4.0f} | music over 150 Hz {mus[0]:4.0f} then {mus[1]:4.0f} | band {so} bass {sb}",flush=True)
R=np.array(R); print("middle value: "+", ".join(f"{k} {np.nanmedian(R[:,i]):.1f}" for i,k in enumerate("tempo;drop voice;drop band;drop bass;drop drums;before voice;before band;before bass;before drums;others against voice;bare %;step above 300 Hz;band hits on odd sixteenths;alike 4 bars ago;lows before;lows in drop;music before;music in drop".split(";"))))
