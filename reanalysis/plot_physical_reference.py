"""Render Fig. 9 from the archived P4 derived tables (no new trajectories).
Run: python plot_physical_reference.py PATH_TO_P4_ANALYSIS figures/physical_reference.pdf
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(sys.argv[1])
e=pd.read_csv(p/'matched_timing.csv').query('K>.30')
s=pd.read_csv(p/'spectrum.csv')
w=pd.read_csv(p/'paired_alignment.csv').merge(s[['L','K','t','m2_fft']],on=['L','K','t'],validate='many_to_one')
w=w.query('m2_fft>=.05 and m2_fft<.20')
assert len(e)==96 and len(w)==844
rates=[(w[str(n)]>=.90).mean() for n in (64,128,256)]
assert np.allclose(rates,[.57938,.78792,.91469],atol=1e-5)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),layout='constrained')
for k,c,m in zip([.44,.5,.6],['#0072B2','#D55E00','#009E73'],['o','s','^']):
 d=e[e.K==k];ax[0].scatter(d.M2_t,d.E_t,label=f'K = {k:.2f}',s=22,alpha=.65,c=c,marker=m)
ax[0].plot([1,2000],[1,2000],'--',c='.45',lw=.9)
ax[0].set(xscale='log',yscale='log',xlabel=r'V2 $t_M$ (sweeps)',ylabel=r'V3/V5 $t_E$ (sweeps)')
ax[0].legend(loc='upper left',fontsize=8,frameon=False)
ax[0].set_title('(a) Condition-matched crossings',fontsize=10)
bars=ax[1].bar(['64','128','256'],rates,color=['#9DBBD2','#588CB1','#245E86'],width=.6)
ax[1].set(ylim=(0,1.06),xlabel='Training configurations',ylabel=r'Fraction with alignment $\geq 0.90$')
ax[1].set_title('(b) Physical-variance window',fontsize=10)
for b,y in zip(bars,rates):ax[1].text(b.get_x()+b.get_width()/2,y+.018,f'{100*y:.1f}%',ha='center',fontsize=9)
fig.savefig(sys.argv[2],bbox_inches='tight')
