from pathlib import Path
import pandas as pd, numpy as np, zipfile, sys
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else '../full_summary.zip')
r=lambda n:pd.read_csv(z.open('summary/'+n+'.csv'))
f=open('supplement_final.tex','w')
def w(s): f.write(s+'\n')
s=r('spatial');end=s.loc[s.groupby(['L','K']).t.idxmax()].sort_values(['L','K'])
for sizes in [[8,16],[24,32],[48,64],[96,128]]:
 d=end[end.L.isin(sizes)]
 w(r'\begin{table}[H]\centering\caption{Spatial endpoints for lattice lengths '+', '.join(map(str,sizes))+r'. Horizons vary by size and coupling.}\small\begin{tabular}{rrrrrrrr}\toprule $L$&$K$&$H$&$C_4$&$C_9$&$G_1$&$G_{L/4}$&$\langle|m|\rangle$\\\midrule')
 for a in d.itertuples(): w(f'{a.L}&{a.K:.2f}&{a.t}&{a.TC4:.4f}&{a.TC9:.4f}&{a.C1:.4f}&{a.Cquarter:.4f}&{a.abs_m:.4f}'+r'\\')
 w(r'\bottomrule\end{tabular}\end{table}')
t=r('timing');t=t[t.threshold=='primary'];
for k in [.3,.44,.5,.6]:
 w(r'\begin{table}[H]\centering\caption{Primary timing by size and repetition, $K='+str(k)+r'$. Missing events are unconfirmed. Online available includes the second observation and prediction lag.}\small\begin{tabular}{rrrrrrrr}\toprule $L$&Rep.&$t_C$&$t_E$&$t_O$&Strong $t_E$&Online first&Online available\\\midrule')
 for a in t[t.K==k].itertuples():
  vals=[a.L,a.rep,a.C_t,a.E_t,a.O_t,a.Estrong_t,a.online_t,a.online_confirm_available]
  w('&'.join('--' if pd.isna(v) else str(int(v)) for v in vals)+r'\\')
 w(r'\bottomrule\end{tabular}\end{table}')
f.close()
