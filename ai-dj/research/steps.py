"""the 16 steps of a passage's bar, part by part: kick, clap/snare, hats, bass, band, voice; plus how far the second and fourth sixteenths are pushed late (swing)
steps.py NAME@BPM@FROM@TO ...   X = strongest, x = clear, . = little"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore")
from scipy.signal import butter,sosfilt
sr=22050; H=128; f=lambda y,lo,hi:sosfilt(butter(4,[lo,hi],"bandpass",fs=sr,output="sos"),y); on=lambda y:librosa.onset.onset_strength(y=y,sr=sr,hop_length=H,n_mels=40)
for x in sys.argv[1:]:
    n,bpm,a,b=x.split("@"); bpm,a,b=float(bpm),float(a),float(b); d=np.load(f"learn/{n}.npz"); q=60/bpm; bar=4*q; A=max(0,a-2*bar); s={k:d[k][int(A*sr):int((b+bar)*sr)] for k in d.files}
    K=on(f(s["drums"],35,120)); t=np.arange(len(K))*H/sr; ph=max(np.arange(0,q,.005),key=lambda p:np.interp(np.arange(p,t[-1],q),t,K).sum())
    P={"kick":K,"clap":on(f(s["drums"],1200,4000)),"hats":on(f(s["drums"],7000,10500)),"bass":on(f(s["bass"],40,400)),"band":on(s["other"]),"voice":on(s["vocals"])}
    cl=P["clap"]; beat=[np.interp(np.arange(ph+k*q,t[-1],bar),t,cl).mean() for k in range(4)]; off=(0 if beat[1]+beat[3]>beat[0]+beat[2] else 1)*q; st=ph+off; st+=round((a-A-st)/(2*q))*(2*q); N=max(1,int((b-a)/bar+.3)); print(f"{n} {int(a//60)}:{a%60:04.1f} {N} bars, {bpm:g} BPM")
    for k,o in P.items():
        m=np.maximum.reduce([np.roll(o,j) for j in range(-3,4)]); g=np.array([[np.interp(st+(i+j/16)*bar,t,m) for j in range(16)] for i in range(N)]); p=g.mean(0)-np.percentile(o,20); p/=p.max()+1e-9
        fine=np.arange(-.02,.06,.002); late=[fine[np.argmax([np.interp(st+(np.arange(N)[:,None]+(4*np.arange(4)+j)/16)*bar+z,t,o).mean() for z in fine])] for j in (1,3)] if k=="hats" else None
        print(f"   {k:5} "+" ".join("".join("X" if v>.7 else "x" if v>.4 else "." for v in p[i:i+4]) for i in (0,4,8,12))+f"   bars alike {np.mean([np.corrcoef(g[i],g[i-1])[0,1] for i in range(1,N)]) if N>1 else 0:.2f}"+(f"   second and fourth sixteenth late by {late[0]*1000:.0f} and {late[1]*1000:.0f} ms" if late else ""))
