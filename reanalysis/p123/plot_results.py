import sys
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
d=pd.read_csv(p/'p1_cell_time.csv')
w=pd.read_csv(p/'p3_wrap_summary.csv')
g=d.merge(w,on=['L','K','t','n'])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for K,color in zip([.3,.44,.5,.6],['#777777','#bc8b32','#3979b3','#458b65']):
    q=d[(d.L==128)&(d.K==K)&(d.t>0)]
    ax[0].plot(q.t,q.R_I_screened,'o-',ms=2,lw=1.5,label=f'K={K:.2f}',color=color)
    ax[0].plot(q.t,q.R_G2_unbiased,'--',lw=1,color=color)
q=g[(g.L==128)&(g.K==.5)&(g.t>0)]
for col,label,color in [('P_any_wrap','Any wrapping','#d1842f'),('P_same_cluster_both_wrap','Both axes, same cluster','#986caf'),('abs_m','Mean |m|','#458b65')]:
    ax[1].plot(q.t,q[col],'.-',label=label,color=color)
ax[1].plot(q.t,q.R_I_screened/q.L,'.-',label='R_I / L',color='#3979b3')
for a in ax:a.set_xscale('log');a.set_xlabel('Time (sweeps)');a.legend(frameon=False)
ax[0].set_yscale('log');ax[0].set_ylabel('Length (lattice units)');ax[0].set_title('L=128: MI (solid), squared correlation (dashed)')
ax[1].set_ylabel('Probability or normalized measure');ax[1].set_ylim(-.02,1.04);ax[1].set_title('L=128, K=0.50: geometry vs. information')
fig.savefig(p/'information_and_wrapping.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
q=g[(g.K==.5)&(g.t==2)]
axs[0].plot(q.L,q.P_any_wrap,'o-',label='Any wrapping')
axs[0].plot(q.L,q.P_same_cluster_both_wrap,'s-',label='Both axes, same cluster')
axs[0].set_ylim(0,1.05);axs[0].set_ylabel('Wrapping probability');axs[0].legend(frameon=False)
axs[1].plot(q.L,q.R_I_screened/q.L,'o-',label='R_I / L')
axs[1].plot(q.L,q.abs_m,'s-',label='Mean |m|');axs[1].legend(frameon=False)
for a in axs:a.set_xlabel('Lattice side L');a.set_title('K=0.50, t=2 sweeps')
fig.savefig(p/'early_size_comparison.png',dpi=180);plt.close(fig)
