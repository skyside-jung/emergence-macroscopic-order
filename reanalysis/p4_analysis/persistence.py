"""Observed snapshot recurrence; not survival of an identical cluster or continuous wrapping."""
import sys
import pandas as pd,numpy as np
r=pd.read_csv(sys.argv[1]); o=sys.argv[2]
rec=[]
for (L,K),d in r.groupby(['L','K']):
    w=d.pivot(index='replica',columns='t',values='wrap_mask').to_numpy()>0
    b=d.pivot(index='replica',columns='t',values='same_cluster_both').to_numpy()>0
    t=np.sort(d.t.unique())
    for k,arr in [('any',w),('same_both',b)]:
        for i,x in enumerate(t):
            count=arr[:,i].sum()
            three=arr[:,i:i+3].all(1).sum() if i+2<len(t) else np.nan
            last=arr[:,i:].all(1).sum() if i+2<len(t) else np.nan
            rec.append(dict(L=L,K=K,t=x,kind=k,P=arr[:,i].mean(),n_at=count,end_3=t[i+2] if i+2<len(t) else np.nan,P_3=three/len(arr),P_3_given_now=three/count if count>0 else np.nan,P_all_observed_remaining=last/len(arr),remaining_n=len(t)-i,endpoint=t[-1]))
p=pd.DataFrame(rec);p.to_csv(o,index=False)
print(p.query("L==128 and kind=='any' and K in [0.3,0.5] and t in [1,2,8,32,122,298,655]").to_string(index=False))
