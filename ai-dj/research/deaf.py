"""how much of the singing the lyric reader hears with its speech filter on and off, and how many words it makes up where nobody sings
deaf.py NAME ...   the unfiltered words are kept in learn/NAME_all.json"""
import sys,os,json,numpy as np,librosa,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from faster_whisper import WhisperModel; from djai import words
net=WhisperModel(words.MODEL,device="cpu",compute_type="int8",download_root=os.environ["DJAI_MODELS"]+"/words",cpu_threads=2)
for n in sys.argv[1:]:
    v=np.load(f"learn/{n}.npz")["vocals"]; h=11025; k=len(v)//h; e=20*np.log10(np.sqrt((v[:k*h].reshape(k,h)**2).mean(1))+1e-6); sung=e>np.percentile(e,95)-15; quiet=e<np.percentile(e,95)-30
    y=librosa.resample(v,orig_sr=22050,target_sr=16000); y=(y/np.abs(y).max()).astype(np.float32); s,_=net.transcribe(y,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
    off=[(float(w.start),float(w.end),w.word.strip()) for x in s for w in (x.words or [])]; json.dump(off,open(f"learn/{n}_all.json","w")); on=json.load(open(f"learn/{n}_words.json"))
    def score(W):
        m=np.zeros(k,bool); bad=0
        for w in W: a,b=int(max(0,w[0]-.75)*2),int((w[1]+.75)*2)+1; m[a:b]=True; c=quiet[int(w[0]*2):int(w[1]*2)+1]; bad+=bool(len(c) and c.all())
        return f"{len(W):3d} words, {100*(m&sung).sum()/max(1,sung.sum()):3.0f}% of the singing covered, {bad} where nobody sings"
    print(f"{n:9} filter on: {score(on)} | off: {score(off)}",flush=True)
