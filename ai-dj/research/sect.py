"""how full each stretch is: band against voice, which octaves the band fills, how many notes a bar; per 4 bars, one line"""
import sys,numpy as np,librosa,warnings; warnings.filterwarnings("ignore")
name,bpm=sys.argv[1],float(sys.argv[2]); a0,a1=(float(x) for x in sys.argv[3].split("-")); d=np.load(f"learn/{name}.npz"); sr=22050; st={k:d[k] for k in d.files}
step=240/bpm*4; ref=np.percentile([np.mean(sum(st.values())[int(t*sr):int((t+step)*sr)]**2) for t in np.arange(0,len(st["bass"])/sr-step,step)],95)
db=lambda x:10*np.log10(np.mean(x**2)/ref+1e-7); f=librosa.fft_frequencies(sr=sr,n_fft=2048)
print(name,"  time   voice band(b+o) drums | band octaves 60-120-250-500-1k-2k-4k-10k (dB vs the band's total) | onsets/bar band, drums | voice spread")
for t in np.arange(a0,a1-step/2,step):
    s=slice(int(t*sr),int((t+step)*sr)); band=st["other"][s]+st["bass"][s]; S=(np.abs(librosa.stft(band))**2).mean(1); e=[60,120,250,500,1000,2000,4000,10000]
    o=[10*np.log10(S[(f>=a)&(f<b)].sum()/S.sum()+1e-9) for a,b in zip(e,e[1:])]
    n=lambda x:len(librosa.onset.onset_detect(y=x,sr=sr,delta=0.12))/4 if db(x)>-35 else 0
    print(f"  {int(t//60)}:{t%60:04.1f} {db(st['vocals'][s]):6.1f} {db(band):6.1f} {db(st['drums'][s]):6.1f} | "+" ".join(f"{x:4.0f}" for x in o)+f" | {n(band):4.1f} {n(st['drums'][s]):4.1f}")
