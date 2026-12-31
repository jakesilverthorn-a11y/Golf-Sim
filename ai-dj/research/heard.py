"""which instruments a passage's band seems to hold, by the app's own recognizer (a guess, not an ear)
heard.py NAME@FROM@TO ..."""
import sys,os,numpy as np,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from djai import palette
for x in sys.argv[1:]:
    n,a,b=x.split("@"); a,b=float(a),float(b); y=np.load(f"learn/{n}.npz")["other"][int(a*22050):int(b*22050)]; h=palette.listen(y[None],22050); print(f"{n:8} {int(a//60)}:{a%60:02.0f}-{int(b//60)}:{b%60:02.0f}  "+", ".join(f"{k} {v:.2f}" for k,v in list(h.items())[:6] if v>.02),flush=True)
