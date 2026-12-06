"""Independent lifted-coordinate BFS reference for wrapping; finite-size mass diagnostics."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from wrapping import wrap
def bfs(s):
    L=len(s);seen={};flags=0;both=0;big=0;wbig=0
    for i in range(L):
        for j in range(L):
            if (i,j) in seen:continue
            seen[i,j]=(0,0);q=[(i,j)];w=0
            for a,b in q:
                x,y=seen[a,b]
                for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                    u,v=(a+dy)%L,(b+dx)%L
                    if s[u,v]!=s[a,b]:continue
                    if (u,v) not in seen:seen[u,v]=(x+dx,y+dy);q.append((u,v))
                    else:
                        X,Y=seen[u,v];w|=(1 if X!=x+dx else 0)|(2 if Y!=y+dy else 0)
            big=max(big,len(q));flags|=w;both|=w==3
            if w:wbig=max(wbig,len(q))
    return big,flags,both,wbig
rng=np.random.default_rng(786)
for L in [4,8,16]:
    a=(rng.random((100,L,L))<rng.uniform(.1,.9,(100,1,1))).astype(np.int8)
    assert np.array_equal(wrap(a,L),np.array([bfs(x) for x in a]))
print('300 random-array independent BFS cases matched')
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
d=pd.read_csv(p/'p3_wrap_replicas.csv.gz')
rows=[]
for (K,t),g in d[d.t.isin([0,1,2,4,8,16,32,128])].groupby(['K','t']):
    for Lmin in [16,32,64]:
        h=g[g.L>=Lmin].groupby('L').largest_mass.mean()
        if len(h)<3:continue
        D,ic=np.polyfit(np.log(h.index),np.log(h.values),1)
        rows.append(dict(K=K,t=t,Lmin=Lmin,Lmax=max(h.index),n=len(h),largest_mass_size_exponent=D))
pd.DataFrame(rows).to_csv(p/'p3_mass_fits.csv',index=False)
