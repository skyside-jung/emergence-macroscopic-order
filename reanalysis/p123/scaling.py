"""Exploratory fits, fixed windows, no post-fit claims of independent confirmation."""
import sys
import numpy as np,pandas as pd
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
d=pd.read_csv(p/'p1_cell_time.csv')
foc=d[d.K.isin([.3,.44,.5,.6])].copy()
metrics=['R_I_screened','R_G2_unbiased','R_C_raw','xi2','nonzero_length']
rows=[]
for (L,K),g in foc.groupby(['L','K']):
    for a,b in [(2,16),(8,32),(32,128),(128,512)]:
        for metric in metrics:
            s=g[g.t.between(a,b)&g[metric].gt(0)]
            if len(s)<4:continue
            x=np.log(s.t);y=np.log(s[metric]); slope,ic=np.polyfit(x,y,1)
            r2=1-np.sum((y-ic-slope*x)**2)/np.sum((y-y.mean())**2)
            rows.append(dict(L=L,K=K,tmin=a,tmax=b,metric=metric,n=len(s),beta=slope,r2=r2,
                             max_R_over_L=s[metric].max()/L))
pd.DataFrame(rows).to_csv(p/'p2_growth_fits.csv',index=False)
rows=[]
for K,g in foc.groupby('K'):
    for mode,v in [('fixed',32),('fixed',128),('scaled_L2',.01),('scaled_L2',.1),('scaled_L2',1),('endpoint',None)]:
        for metric in ['R_I_screened','R_G2_unbiased']:
            for sizes in [(8,128),(32,128),(64,128)]:
                ls=[];rs=[]
                for L,a in g.groupby('L'):
                    if not sizes[0]<=L<=sizes[1]:continue
                    a=a[a.t.gt(0)&a[metric].gt(0)]
                    if a.empty:continue
                    tmax=a.t.max(); tmin=a.t.min()
                    target=tmax if mode=='endpoint' else v if mode=='fixed' else v*L*L
                    if not tmin<=target<=tmax:continue
                    val=np.exp(np.interp(np.log(target),np.log(a.t),np.log(a[metric])))
                    ls.append(L);rs.append(val)
                if len(ls)<3:continue
                alpha,intercept=np.polyfit(np.log(ls),np.log(rs),1)
                rows.append(dict(K=K,mode=mode,time=v,metric=metric,Lmin=sizes[0],Lmax=sizes[1],n=len(ls),alpha=alpha))
pd.DataFrame(rows).to_csv(p/'p2_size_fits.csv',index=False)
