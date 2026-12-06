"""Exploratory matched-cell/time analysis of archived V2 and V3/V5 streams.
Usage: python compare.py FULL_SUMMARY_ZIP P1_CSV P3_WRAP_SUMMARY SPECTRUM_CSV OUTDIR
No trajectory pairing is assumed.
"""
import sys, zipfile, pathlib
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,brier_score_loss,roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
z=zipfile.ZipFile(sys.argv[1]); p1=pd.read_csv(sys.argv[2]); wrap=pd.read_csv(sys.argv[3]); spec=pd.read_csv(sys.argv[4]); out=pathlib.Path(sys.argv[5])
def r(n): return pd.read_csv(z.open('summary/'+n+'.csv'))
a=r('representation'); tt=r('timing').query("threshold=='primary'").copy(); s=r('spatial')
keys=['L','K','t']
phys=s.merge(spec,on=keys,validate='one_to_one').merge(p1[keys+['R_I_screened','R_G2_unbiased','I_sum_jackknife','G2_sum_unbiased','range_resolved']],on=keys,validate='one_to_one').merge(wrap[keys+['P_any_wrap','P_same_cluster_both_wrap']],on=keys,validate='one_to_one')
assert len(phys)==1360
assert np.max(abs(phys.m2-phys.m2_fft))<1e-6
assert np.max(abs(phys.trace-1))<1e-6
j=a.merge(phys[keys+['m2','m2_lo','m2_hi','m2_fft','gap_relative','nonzero_max','gap_half1','gap_half2','R_I_screened','R_G2_unbiased','I_sum_jackknife','G2_sum_unbiased','range_resolved','TC4','Cquarter','P_any_wrap','P_same_cluster_both_wrap']],on=keys,validate='many_to_one')
assert len(j)==len(a)
j['hit']=(j.alignment>=.90).astype(int)
j['log_m2']=np.log(j.m2)
j['log_ratio']=np.log(j.m2_fft/j.nonzero_max)
j['log_n']=np.log(j.budget); j['log_L']=np.log(j.L)
j['log_RI']=np.log1p(j.R_I_screened.fillna(0)/j.L)
j['log_RG2']=np.log1p(j.R_G2_unbiased.where(j.range_resolved).fillna(0)/j.L)
j['log_I']=np.log1p(j.I_sum_jackknife.clip(lower=0)/j.L)
j['log_G2']=np.log1p(j.G2_sum_unbiased.clip(lower=0)/j.L)
# explicitly fixed models; no hyperparameter selection. all rows including weak K and t0.
base=['log_n','log_L','log_m2']
spectral=base+['log_ratio']
models={'M0_m2':base,'M1_spectrum':spectral,'M2_plus_spatial_C2':spectral+['log_RG2','log_G2','Cquarter'],'M3_plus_information':spectral+['log_RI','log_I','TC4'],'M4_all':spectral+['log_RG2','log_G2','Cquarter','log_RI','log_I','TC4','P_any_wrap','P_same_cluster_both_wrap']}
records=[];pred=[]
# holding out entire sizes or couplings avoids reuse of matched repeated measures
for group in ['L','K']:
    for family in ['logistic','boosting']:
        for name,cols in models.items():
            probs=np.full(len(j),np.nan)
            for tr,te in LeaveOneGroupOut().split(j,groups=j[group]):
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)) if family=='logistic' else HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=1,random_state=0)
                model.fit(j.iloc[tr][cols],j.hit.iloc[tr]);p=model.predict_proba(j.iloc[te][cols])[:,1];probs[te]=p
                y=j.hit.iloc[te];records.append(dict(holdout=group,family=family,model=name,fold=str(j[group].iloc[te[0]]),n=len(te),logloss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan))
            y=j.hit;records.append(dict(holdout=group,family=family,model=name,fold='ALL',n=len(j),logloss=log_loss(y,probs),brier=brier_score_loss(y,probs),auc=roc_auc_score(y,probs)))
            pred.append(pd.DataFrame(dict(holdout=group,family=family,model=name,L=j.L,K=j.K,t=j.t,rep=j.rep,budget=j.budget,hit=y,p=probs)))
pd.DataFrame(records).to_csv(out/'cv_metrics.csv',index=False)
pd.concat(pred).to_csv(out/'cv_predictions.csv.gz',index=False)
# Unconditional learning curves at each matched (L,K,t), all 4 learning reps; no selection on tE.
j.groupby(keys+['budget']).agg(alignment=('alignment','mean'),hit=('hit','mean')).reset_index().to_csv(out/'learning_curves.csv',index=False)
wide=j.pivot(index=keys+['rep'],columns='budget',values='alignment').reset_index()
wide.to_csv(out/'paired_alignment.csv',index=False)
# Compare the primary E criterion with the ideal uniform-mode population variance reference
# and gap crossing, using same sampled grid and 2 consecutive points.
def first2(d,cond):
    x=d.loc[cond & cond.shift(-1,fill_value=False),'t']
    return x.iloc[0] if len(x) else np.nan
cross=[]
for (L,K),d in phys.groupby(['L','K']):
    d=d.sort_values('t').reset_index(drop=True)
    cross.append(dict(L=L,K=K,M2_t=first2(d,d.m2>=.10),M2half1_t=first2(d,d.m2_half1>=.10),M2half2_t=first2(d,d.m2_half2>=.10),M2lo_t=first2(d,d.m2_lo>=.10),M2hi_t=first2(d,d.m2_hi>=.10),gap_positive_t=first2(d,d.gap_relative>0),V2_O_t=first2(d,(d.abs_m>=.5)&(d.Cquarter>=.25))))
cross=pd.DataFrame(cross)
cross.to_csv(out/'physical_crossings.csv',index=False)
e=tt.merge(cross,on=['L','K'],validate='many_to_one')
e=e.merge(phys[keys+['m2','gap_relative','R_I_screened','P_any_wrap','TC4','abs_m']],left_on=['L','K','E_t'],right_on=keys,how='left',validate='many_to_one')
e['E_over_M2']=e.E_t/e.M2_t;e['E_over_O']=e.E_t/e.O_t;e['RI_over_L']=e.R_I_screened/e.L
e.to_csv(out/'matched_timing.csv',index=False)
# physical only vs observation: no single trajectory correspondence
print('m2 max error',abs(phys.m2-phys.m2_fft).max(),'trace max error',abs(phys.trace-1).max())
print('CV pooled');print(pd.DataFrame(records).query("fold=='ALL'").to_string(index=False))
f=e.query('K>.3'); print('crossings E<M2, =, >',sum(f.E_t<f.M2_t),sum(f.E_t==f.M2_t),sum(f.E_t>f.M2_t));print('E interval within any of two half crossing range',sum((f.E_t>=f[['M2half1_t','M2half2_t']].min(axis=1))&(f.E_t<=f[['M2half1_t','M2half2_t']].max(axis=1))))
print('RANGES at E',f[['m2','gap_relative','RI_over_L','P_any_wrap','abs_m','E_over_M2','E_over_O']].quantile([0,.25,.5,.75,1]).to_string())
print('paired alignment',[(int(n),float((wide[n]>=.9).mean())) for n in [64,128,256]],'256>64',float((wide[256]>wide[64]).mean()))
print('alignment near thresholds by budget',j.query('m2>=.05 and m2<.2').groupby('budget').hit.agg(['mean','size']).to_string())
# output figures
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,3,figsize=(12,3.8))
for k,col in zip([.44,.5,.6],['#1b9e77','#d95f02','#7570b3']):
    d=f[f.K==k];ax[0].scatter(d.M2_t,d.E_t,label=f'K={k}',alpha=.55,s=20,color=col)
    g=d.groupby('L').median(numeric_only=True);ax[1].plot(g.index,g.RI_over_L,'o-',label=f'K={k}',color=col)
ax[0].plot([1,2000],[1,2000],'--',c='gray');ax[0].set(xscale='log',yscale='log',xlabel='Independent V2 m² crossing (sweeps)',ylabel='V3/V5 recovery (sweeps)');ax[0].legend()
ax[1].set(xscale='log',xlabel='L',ylabel='Median $R_I/L$ at recovery')
for bud,co in zip([64,128,256],['#999999','#4477aa','#228833']):
    q=j[j.budget==bud].copy();q['bin']=pd.cut(q.m2,np.geomspace(.00002,1,21),include_lowest=True);g=q.groupby('bin',observed=True).agg(x=('m2','median'),y=('hit','mean'),n=('hit','size'));ax[2].plot(g.x,g.y,'o-',ms=3,label=str(bud),color=co)
ax[2].axvline(.1,ls='--',c='gray');ax[2].set(xscale='log',xlabel='Independent V2 mean m²',ylabel='P(alignment ≥ 0.90)');ax[2].legend(title='Training n')
fig.tight_layout();fig.savefig(out/'timing_and_alignment.png',dpi=180);plt.close(fig)
