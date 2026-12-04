from pathlib import Path
import zipfile, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, hashlib, json
out=Path(__file__).resolve().parent; fig=out/'figures'; fig.mkdir(exist_ok=True)
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else out.parent/'full_summary.zip'); core=zipfile.ZipFile(sys.argv[2] if len(sys.argv)>2 else out.parent/'core_summary.zip')
def r(s): return pd.read_csv(z.open('summary/'+s+'.csv'))
def save(d,n): d.to_csv(out/(n+'.csv'),index=False)
def finish(f,n): f.tight_layout(); f.savefig(fig/(n+'.pdf'));f.savefig(fig/(n+'.png'),dpi=160);plt.close(f)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
t=r('timing'); t['complete']=t[['C_t','E_t','O_t']].notna().all(axis=1);t['ordered']=(t.C_t<t.E_t)&(t.E_t<t.O_t);t['online_early']=t.online_t<t.O_t;t['online_confirm_early']=t.online_confirm_available<t.O_t
save(t.groupby(['threshold','K']).agg(n=('L','size'),complete=('complete','sum'),ordered=('ordered','sum'),E=('E_t','count'),O=('O_t','count'),strong=('Estrong_t','count'),online_early=('online_early','sum'),online_confirm_early=('online_confirm_early','sum')).reset_index(),'timing_counts')
b=r('crossing_frequencies');save(b.groupby(['threshold','K'])[['n','complete','ordered']].sum().reset_index(),'bootstrap_counts')
p=t.query("threshold=='primary'");med=p.groupby(['K','L'])[['C_t','E_t','O_t','Estrong_t','online_t','online_confirm_available']].median().reset_index();save(med,'timing_medians');
f,ax=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
for a,k in zip(ax,[.44,.5,.6]):
 d=p[p.K==k]; m=med[med.K==k]
 for col,lab in [('C_t','Local dependence'),('E_t','Representation'),('O_t','Global order'),('online_confirm_available','Online confirmation')]:
  a.scatter(d.L,d[col],s=9,alpha=.25);a.plot(m.L,m[col],marker='o',ms=3,label=lab)
 a.set(xscale='log',yscale='log',title=f'K={k:.2f}',xlabel='L');a.set_xticks([8,16,32,64,128],labels=[8,16,32,64,128]);a.grid(alpha=.2)
ax[0].set_ylabel('Sweeps');ax[2].legend(fontsize=7);finish(f,'timing')
a=r('representation');aa=a.merge(p[['L','K','rep','E_t']],left_on=['L','K','rep','t'],right_on=['L','K','rep','E_t']);budget=aa.groupby(['K','budget'])[['alignment','variance','gap','skill','persist_skill','null_alignment','random_alignment']].median().reset_index();save(budget,'budget_at_recovery')
f,ax=plt.subplots(1,2,figsize=(8,3.4))
for k in [.44,.5,.6]:
 d=budget[budget.K==k];ax[0].plot(d.budget,d.alignment,marker='o',label=f'K={k}');ax[1].plot(d.budget,d.persist_skill,marker='o',label=f'K={k}')
ax[0].set(ylabel='Median alignment',xlabel='Training trajectories');ax[1].set(ylabel='Median persistence-relative skill',xlabel='Training trajectories');ax[1].axhline(0,ls='--',color='gray');ax[0].legend();finish(f,'budget')
h=r('holm');h['significant']=h.holm_p<.05;save(h.groupby(['K','baseline']).significant.agg(['sum','count']).reset_index(),'holm_counts')
s=r('spatial');last=s.loc[s.groupby(['L','K']).t.idxmax()];save(last,'spatial_endpoints')
f,ax=plt.subplots(2,2,figsize=(9,6))
for k in [0,.3,.44,.5,.6]:
 d=s[(s.L==128)&(s.K==k)&(s.t>0)];
 for aa,col in zip(ax.flat,['TC4','abs_m','Cquarter','cluster']):
  aa.plot(d.t,d[col],label=f'K={k:.2f}');aa.fill_between(d.t.to_numpy(),d[col+'_lo'].to_numpy(),d[col+'_hi'].to_numpy(),alpha=.10);aa.set_xscale('log')
for aa,lab in zip(ax.flat,['2x2 total correlation (bits)','Mean |m|','Correlation at L/4','Largest cluster fraction']): aa.set(xlabel='Sweeps',ylabel=lab)
ax[0,0].legend(fontsize=7);finish(f,'spatial')
e=r('exact');save(e[e.t==200],'exact_endpoints');f,ax=plt.subplots(1,2,figsize=(8,3.4))
for init,d in e.query('N==12 and K==0.8').groupby('initial'):
 ax[0].plot(d.t,d.TC,label=init);ax[1].plot(d.t,d.abs_m,label=init)
for aa,lab in zip(ax,['Total correlation (bits)','Mean |m|']):aa.set(xlabel='Sweeps',ylabel=lab);aa.legend(fontsize=7)
finish(f,'exact')
g=r('coding_gains');cols=[c for c in g if c.startswith('gain_vs')];records=[]
for (n,k),d in g.groupby(['n','K']):
 for c in cols: records.append(dict(n=n,K=k,baseline=c[8:],cells=len(d),wins=int((d[c]>0).sum()),ties=int((d[c]==0).sum()),median_bits=d[c].median(),min_bits=d[c].min(),max_bits=d[c].max()))
save(pd.DataFrame(records),'coding_comparison');f,ax=plt.subplots(1,2,figsize=(9,3.6))
for col,lab in [('gain_vs_constant_d1','Constant'),('gain_vs_persist_d1','Persistence'),('gain_vs_uniform_d1','Known mean')]:
 d=g[g.n==2048].groupby('K')[col].median();ax[0].plot(d.index,d.values/2048,marker='o',label=lab)
d=g[g.n==2048].groupby('L').gain_vs_micro_d1.median();ax[1].bar(d.index.astype(str),d.values/2048);ax[0].axhline(0,color='gray',ls='--');ax[0].legend(fontsize=8);ax[0].set(xlabel='K',ylabel='Median savings (bits/target)');ax[1].set(xlabel='L',ylabel='Savings vs micro ridge (bits/target)');finish(f,'coding')
tr=r('transfer');q=tr.pivot(index=['L','K','rep','initial','model'],columns='mode',values='actual_bits').reset_index();q['penalty_bits_per_target']=(q.source-q.local)/2048;save(q,'transfer_paired');save(q.groupby(['initial','K','model']).penalty_bits_per_target.agg(['median','min','max']).reset_index(),'transfer_summary')
st=r('size_transfer');q2=st.pivot(index=['target_L','rep','model'],columns='source_L',values='actual_bits').reset_index();q2['penalty_bits_per_target']=[(row[16]-row[row.target_L])/2048 for _,row in q2.iterrows()];save(q2,'size_transfer_paired');save(q2.groupby(['target_L','model']).penalty_bits_per_target.agg(['median','min','max']).reset_index(),'size_transfer_summary')
# Oracle: matched subset, pool cases within cell/repetition, then descriptive median of cell-level ratios.
ors=[]
for n in z.namelist():
 if n.endswith('/oracle.csv'):
  d=pd.read_csv(z.open(n)); folder=n.split('/');L=int(folder[1][1:4]);K=int(folder[1].split('_K')[1])/1000;rep=int(folder[2][3:]);v=d.groupby('model')[['mse','logloss']].mean().reset_index();v['L']=L;v['K']=K;v['rep']=rep;ors.append(v)
o=pd.concat(ors,ignore_index=True);save(o,'oracle_matched_cell_metrics');oo=o.pivot(index=['L','K','rep'],columns='model',values='mse'); ratios=oo.div(oo.oracle,axis=0).reset_index();save(ratios.groupby('K').median(numeric_only=True).reset_index(),'oracle_median_mse_ratios')
# Verify uploaded summary file bytes against manifest and shared CORE summaries.
checks=[]
for name,archive in [('full',z),('core',core)]:
 m=json.loads(archive.read('manifest.json'));files=m['files']; print(name,'manifest type',type(files),str(files)[:200]);
 for n in archive.namelist():
  if n.startswith('summary/') and n in core.namelist() and n in z.namelist() and name=='full': checks.append({'file':n,'identical':z.read(n)==core.read(n)})
save(pd.DataFrame(checks),'core_full_summary_comparison')
print('DONE');print(pd.read_csv(out/'oracle_median_mse_ratios.csv').to_string(index=False));print(pd.read_csv(out/'size_transfer_summary.csv').to_string(index=False))
