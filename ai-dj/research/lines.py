"""which moment of the original each sung stretch of a remix has the words of, and how much faster it is sung; for remixes whose singer is not the original recording
lines.py ORIGINAL REMIX REMIX_BPM"""
import sys,json,re,os
o,r,bpm=sys.argv[1],sys.argv[2],float(sys.argv[3]); W=lambda n:[(re.sub(r"[^a-z]","",str(w[-1] if isinstance(w[-1],str) else w[0]).lower()),float(next(v for v in w if isinstance(v,(int,float))))) for w in json.load(open(next(p for p in (f"learn/{n}_all.json",f"learn/{n}_words.json") if os.path.exists(p))))]
A,B=[w for w in W(o) if w[0]],[w for w in W(r) if w[0]]; print(len(A),"words heard in the original,",len(B),"in the remix"); i=0; used=0
while i<len(B):
    best=(0,0)
    for j in range(len(A)):
        n=m=0; p=q=0
        while i+p<len(B) and j+q<len(A):
            if B[i+p][0]==A[j+q][0]: n+=1; p+=1; q+=1; m=0; last=(p,q)
            elif m<2: m+=1; p,q=(p+1,q+1)
            else: break
        if n>best[0]: best=(n,j,last)
    if best[0]>=4:
        n,j,(p,q)=best; dr=B[i+p-1][1]-B[i][1]; do=A[j+q-1][1]-A[j][1]; bar=240/bpm; print(f"  remix {int(B[i][1]//60)}:{B[i][1]%60:04.1f} (bar {B[i][1]/bar:5.1f}, {dr/bar:4.1f} bars) = original {int(A[j][1]//60)}:{A[j][1]%60:04.1f} for {do:4.1f} s, {n:2d} words, sung x{do/max(dr,.1):.2f}"); i+=p; used+=n
    else: i+=1
print(f"  {used} of {len(B)} words placed")
