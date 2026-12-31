"""how bare is the singing: share of sung half-seconds in which the band is under the voice by 6 dB or more, by section"""
import sys,numpy as np
sr=22050
for x in sys.argv[1:]:
    n,a,b=x.split(":")[0],*map(float,x.split(":")[1].split("-")); d=np.load(f"learn/{n}.npz"); h=sr//2
    s=slice(int(a*sr),int(b*sr)); v=d["vocals"][s]; r=(d["other"]+d["bass"]+d["drums"])[s]; k=len(v)//h
    e=lambda y:10*np.log10((y[:k*h].reshape(k,h)**2).mean(1)+1e-9); V,R=e(v),e(r); on=V>np.percentile(V,95)-15; g=(V-R)[on]
    print(f"{x:24} everything else against the voice: median {-np.median(g):+5.1f} dB; sung moments left bare (6 dB+ under): {100*np.mean(g>6):3.0f}%")
