"""Reanalysis of archived V2 snapshots; no simulation. Usage: python analyze_v2.py ZIP OUTDIR."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import sys, zipfile, io, re, pathlib, json
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft
from scipy.special import xlogy
from concurrent.futures import ProcessPoolExecutor

def f(c):
    c=np.clip(c,-1,1)
    return (xlogy(1+c,1+c)+xlogy(1-c,1-c))/(2*np.log(2))

def moments(a,r):
    den=a.sum(-1); num=(a*r*r).sum(-1)
    out=np.full_like(den,np.nan,dtype=float)
    ok=(den>0)&(num>0)
    out[ok]=np.sqrt(num[ok]/den[ok])
    return den,num,out

def cell_work(args):
    path,cell,files=args
    L=int(cell[1:4]); K=int(cell.split('_K')[1])/1000
    with zipfile.ZipFile(path) as z:
        cs=[]; ms=[]; seeds=[]
        for name in sorted(files):
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as a:
                t=a['times']; seeds.extend(a['seeds'].tolist())
                s=np.unpackbits(a['packed'],axis=-1,bitorder='little').astype(np.float32).reshape(16,len(t),L,L)*2-1
                ms.append(s.mean(axis=(-1,-2),dtype=np.float64))
                fx=rfft(s,axis=-1); fy=rfft(s,axis=-2)
                cx=irfft((abs(fx)**2).mean(axis=-2),n=L,axis=-1)/L
                cy=irfft((abs(fy)**2).mean(axis=-1),n=L,axis=-1)/L
                cs.append((cx[...,1:L//2+1]+cy[...,1:L//2+1])/2)
        c=np.concatenate(cs).astype(np.float64); mag=np.concatenate(ms)
        summ=pd.read_csv(z.open(f'V2/{cell}/summary.csv')).set_index('t').loc[t]
        rep=pd.read_csv(z.open(f'V2/{cell}/replicas.csv'))
        err=float(np.max(np.abs(c[...,0]-rep.pivot(index='replica',columns='t',values='C1').loc[:,t].values)))
        errm=float(np.max(np.abs(mag-rep.pivot(index='replica',columns='t',values='m').loc[:,t].values)))
    n,nt,nr=c.shape; r=np.arange(1,nr+1)
    mu=c.mean(0); var=c.var(0,ddof=1)
    I=f(mu); loo=f((n*mu-c)/(n-1)); Ij=n*I-(n-1)*loo.mean(0)
    G2=mu**2-var/n # unbiased at each distance, no clipping
    shuf=((L*L*mag**2-1)/(L*L-1)).mean(0)
    # spatial-shuffle reference exact expectation of raw correlation conditional on each magnetization
    # not a mutual-information correction, separate estimand
    rc=moments(mu,r)[2]; sq=moments(G2,r)
    raw=moments(I,r); corr=moments(Ij,r)
    # trajectory bootstrap, same resample across time & distance; second-order delta bias correction
    rng=np.random.default_rng(981+L*1000+int(K*1000))
    B=300
    w=rng.multinomial(n,np.full(n,1/n),size=B).astype(float)/n
    bmu=(w@c.reshape(n,-1)).reshape(B,nt,nr)
    bv=((w@(c*c).reshape(n,-1)).reshape(B,nt,nr)-bmu*bmu)*n/(n-1)
    bI=f(bmu)-bv/(2*n*np.log(2)*np.maximum(1-bmu*bmu,1e-10))
    bd,bnum,bR=moments(bI,r)
    def quant(x):
        # ignore undefined ratios, track fraction separately
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            return np.nanquantile(x,[.025,.975],axis=0)
    dlo,dhi=quant(bd); rlo,rhi=quant(bR)
    row=pd.DataFrame({'L':L,'K':K,'t':t,'n':n,'I_sum_raw':raw[0],'I_sum_jackknife':corr[0],
                      'I_num_jackknife':corr[1],'R_I_raw':raw[2],'R_I_jackknife':corr[2],
                      'I_sum_lo':dlo,'I_sum_hi':dhi,'R_I_lo_conditional':rlo,'R_I_hi_conditional':rhi,
                      'R_defined_boot_fraction':np.isfinite(bR).mean(0),'R_C_raw':rc,
                      'G2_sum_unbiased':sq[0],'R_G2_unbiased':sq[2],
                      'I1':I[:,0],'G1':mu[:,0],'G_L2':mu[:,-1],
                      'G_shuffle':shuf,'I_shuffle_sum':nr*f(shuf),
                      'abs_m':summ.abs_m.values,'cluster':summ.cluster.values,'TC4':summ.TC4.values,
                      'TC9':summ.TC9.values,'xi2':summ.xi2.values,'xi2_defined_fraction':summ.xi2_defined_fraction.values,
                      'nonzero_length':summ.nonzero_length.values})
    dist=pd.DataFrame({'L':L,'K':K,'t':np.repeat(t,nr),'r':np.tile(r,nt),
                      'G':mu.ravel(),'G_se':np.sqrt(var/n).ravel(),'I_plugin':I.ravel(),
                      'I_jackknife':Ij.ravel(),'G2_unbiased':G2.ravel()})
    return row,dist,err,errm,len(set(seeds)),len(t)*n

def main():
    path,out=sys.argv[1:3]; out=pathlib.Path(out); out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path) as z:
        cells={}
        for n in z.namelist():
            if re.fullmatch(r'V2/L\d+_K\d+/raw/chunk_\d+\.npz',n):
                cells.setdefault(n.split('/')[1],[]).append(n)
    results=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,res in enumerate(pool.map(cell_work,[(path,k,v) for k,v in sorted(cells.items())])):
            results.append(res)
            if (i+1)%5==0: print(f'{i+1}/{len(cells)} cells',flush=True)
    tab=pd.concat([x[0] for x in results],ignore_index=True)
    dist=pd.concat([x[1] for x in results],ignore_index=True)
    # Empirical maximum corrected null strength by size (K=0 or t=0);
    # descriptive noise screen, not a physical emergence threshold or formal p-value.
    null=tab[(tab.K==0)|(tab.t==0)].groupby('L').I_sum_jackknife.max()
    tab['null_max_I_sum']=tab.L.map(null)
    tab['range_resolved']=(tab.K>0)&(tab.t>0)&(tab.I_sum_jackknife>tab.null_max_I_sum)&(tab.I_sum_lo>0)&(tab.R_defined_boot_fraction>=.95)&(tab.R_I_jackknife<=tab.L/2)
    tab['R_I_screened']=tab.R_I_jackknife.where(tab.range_resolved)
    tab.to_csv(out/'p1_cell_time.csv',index=False)
    dist.to_csv(out/'p1_distance.csv.gz',index=False,compression='gzip')
    audit={'cells':len(cells),'snapshots':sum(x[5] for x in results),'max_G1_error':max(x[2] for x in results),'max_m_error':max(x[3] for x in results),'sum_unique_seeds_within_cells':sum(x[4] for x in results),'cell_times':len(tab),'distance_rows':len(dist),'bootstraps':300}
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)
if __name__=='__main__': main()
