"""separate a whole recording once and keep it: stems at 22 kHz mono, words, beats"""
import sys,json,os,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import numpy as np,librosa
from djai import stems as ST
f,name=sys.argv[1:3]; os.makedirs("learn",exist_ok=True)
if os.path.exists(f"learn/{name}_words.json"): sys.exit()
y=librosa.load(f,sr=44100,mono=False,duration=float(sys.argv[3]) if len(sys.argv)>3 else None)[0]; st=ST._recall(ST._file_key(y,44100),ST.STEMS,y.shape[1]) or ST._separate_neural(y,44100,lambda m:None)
np.savez_compressed(f"learn/{name}.npz",**{k:librosa.resample(v.mean(0),orig_sr=44100,target_sr=22050).astype(np.float32) for k,v in st.items()})
w=ST.words_of(st["vocals"],44100); json.dump([[float(a),float(b),t] for a,b,t in w],open(f"learn/{name}_words.json","w")); print(name,len(w),"words",flush=True)
