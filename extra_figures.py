from pathlib import Path
import zipfile,sys,pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else '../full_summary.zip'); r=lambda n:pd.read_csv(z.open('summary/'+n+'.csv'))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
def finish(f,name):f.tight_layout();f.savefig(Path('figures')/(name+'.pdf'));plt.close(f)
s=r('spatial');f,ax=plt.subplots(1,3,figsize=(10.5,3.4))
for L in [16,32,64]:
 d=s[(s.L==L)&(s.t==32)].sort_values('K')
 for a,col in zip(ax,['TC4','abs_m','Cquarter']):
  a.plot(d.K,d[col],marker='o',ms=3,label=f'L={L}');a.fill_between(d.K.to_numpy(),d[col+'_lo'].to_numpy(),d[col+'_hi'].to_numpy(),alpha=.08)
for a,lab in zip(ax,['Local total correlation (bits)','Mean absolute magnetization','Correlation at L/4']):a.set(xlabel='Coupling K',ylabel=lab);a.axvline(.5*np.log(1+np.sqrt(2)),color='gray',ls=':',lw=1)
ax[0].legend(fontsize=8);finish(f,'coupling')
a=r('representation');f,ax=plt.subplots(2,2,figsize=(8.5,6))
for L,axes in zip([32,128],ax):
 d=a[(a.L==L)&(a.K==.6)&(a.budget==256)&(a.t>0)].groupby('t').median(numeric_only=True).reset_index()
 axes[0].plot(d.t,d.alignment,label='Alignment');axes[0].plot(d.t,d.null_alignment,label='Shuffled');axes[0].plot(d.t,d.gap,label='Relative eigengap');axes[0].axhline(.9,color='gray',ls=':');axes[1].plot(d.t,d.variance,label='Variance fraction');axes[1].plot(d.t,d.abs_m,label='Mean |m|');axes[1].plot(d.t,d.far,label='Long-distance correlation');axes[1].axhline(.1,color='gray',ls=':');axes[1].axhline(.5,color='gray',ls='--',lw=.8)
 for axx in axes:axx.set(xscale='log',xlabel='Sweeps',ylim=(-.03,1.04),title=f'L={L}, K=0.60');axx.legend(fontsize=7,loc='lower right')
finish(f,'recovery')
t=r('timing');f,ax=plt.subplots(1,2,figsize=(8.5,3.4))
for k in [.44,.5,.6]:
 d=t[(t.threshold=='primary')&(t.K==k)].groupby('L')[['E_t','O_t']].median().reset_index()
 for a,col in zip(ax,['E_t','O_t']):a.plot(d.L,d[col]/d.L**2,marker='o',label=f'K={k}')
for a,lab in zip(ax,[r'$t_E/L^2$',r'$t_O/L^2$']):a.set(xscale='log',yscale='log',xlabel='L',ylabel=lab);a.set_xticks([8,16,32,64,128],labels=[8,16,32,64,128]);a.grid(alpha=.2)
ax[0].legend(fontsize=8);finish(f,'scale')
