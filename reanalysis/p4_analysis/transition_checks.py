"""Additional transition-window and sampled-grid diagnostics. Run in output directory."""
import pandas as pd,numpy as np
from sklearn.metrics import log_loss,brier_score_loss,roc_auc_score
d=pd.read_csv('cv_predictions.csv.gz')
s=pd.read_csv('spectrum.csv')
d=d.merge(s[['L','K','t','m2_fft']],on=['L','K','t'])
rec=[]
for label,q in [('near_0.05_0.2',d.query('m2_fft>=.05 and m2_fft<.2')),('near_focus',d.query('m2_fft>=.05 and m2_fft<.2 and K>.3'))]:
 for (h,f,m),g in q.groupby(['holdout','family','model']):
  rec.append(dict(subset=label,holdout=h,family=f,model=m,n=len(g),logloss=log_loss(g.hit,g.p,labels=[0,1]),brier=brier_score_loss(g.hit,g.p),auc=roc_auc_score(g.hit,g.p)))
a=pd.DataFrame(rec);a.to_csv('cv_transition_metrics.csv',index=False)
e=pd.read_csv('matched_timing.csv').query('K>.3').copy()
maps={(L,K):{t:i for i,t in enumerate(sorted(g.t))} for (L,K),g in s.groupby(['L','K'])}
e['delta_grid']=e.apply(lambda r:maps[r.L,r.K][r.E_t]-maps[r.L,r.K][r.M2_t],axis=1)
e.to_csv('primary_grid_offsets.csv',index=False)
print(a.query("subset=='near_focus'").to_string(index=False))
print('grid delta counts',e.delta_grid.value_counts().sort_index().to_string())
print('E <= one grid step',sum(abs(e.delta_grid)<=1))
print('L128',e.query('L==128').groupby('K')[['E_t','M2_t','O_t','m2','gap_relative','RI_over_L','P_any_wrap','abs_m']].median().to_string())
print('m2 crossing vs O lesser',sum(e.M2_t<e.O_t),'gap before E',sum(e.gap_positive_t<e.E_t))
