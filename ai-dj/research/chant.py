"""is there a wordless voice hook in the song: voice that is there, says no words, and comes back the same every few bars?"""
import sys,json,numpy as np,librosa,warnings; warnings.filterwarnings("ignore")
n,bpm=sys.argv[1],float(sys.argv[2]); d=np.load(f"learn/{n}.npz"); W=json.load(open(f"learn/{n}_words.json")); sr=22050; v=d["vocals"]; q=60/bpm
on=librosa.onset.onset_strength(y=d["drums"]+d["bass"],sr=sr,hop_length=256); t=np.arange(len(on))*256/sr
ph=max(np.arange(0,q,0.01),key=lambda p:np.interp(np.arange(p,t[-1],q),t,on).sum()); bar=4*q; N=int((len(v)/sr-ph)/bar)
M=librosa.feature.melspectrogram(y=v,sr=sr,n_mels=40,hop_length=256); L=np.log(M+1e-4); tm=np.arange(L.shape[1])*256/sr
grid=lambda b:np.stack([[np.interp(ph+(b+i/16)*bar,tm,L[k]) for i in range(16)] for k in range(0,40,2)]); G=[grid(b) for b in range(N)]
lev=np.array([10*np.log10(np.mean(v[int((ph+b*bar)*sr):int((ph+(b+1)*bar)*sr)]**2)+1e-9) for b in range(N)]); top=np.percentile(lev,95)
cc=lambda a,b:np.corrcoef((a-a.mean(1,keepdims=True)).ravel(),(b-b.mean(1,keepdims=True)).ravel())[0,1]
print(n,"bar time level words like-2 like-4 like-8 (how alike the voice is to 2, 4 and 8 bars earlier)")
for b in range(8,N):
    w=sum(1 for x in W if ph+b*bar<=x[0]<ph+(b+1)*bar)
    if lev[b]-top>-18: print(f"{b:4d} {int((ph+b*bar)//60)}:{(ph+b*bar)%60:04.1f} {lev[b]-top:5.1f} {w:2d}  {cc(G[b],G[b-2]):5.2f} {cc(G[b],G[b-4]):5.2f} {cc(G[b],G[b-8]):5.2f}  "+"".join("#" if x>-6 else "+" if x>-12 else "." for x in (lambda e:e-e.max())(np.array([20*np.log10(np.sqrt(np.mean(v[int((ph+(b+i/16)*bar)*sr):int((ph+(b+(i+1)/16)*bar)*sr)]**2))+1e-6) for i in range(16)]))))
