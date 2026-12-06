"""Geometric wrapping analysis at archived snapshot times, not exact first-passage time."""
import ctypes, pathlib, sys, zipfile, io, re, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
here=pathlib.Path(__file__).resolve().parent
lib=ctypes.CDLL(str(here/'libwrapping.so'))
fn=lib.wrapping_batch
fn.argtypes=[np.ctypeslib.ndpointer(np.int8,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
def wrap(s,L):
    a=np.ascontiguousarray(s,dtype=np.int8).reshape(-1,L*L)
    o=np.zeros((len(a),4),np.int32);fn(a,L,len(a),o)
    return o
def test():
    L=8
    full=np.ones((L,L),np.int8)
    check=(np.indices((L,L)).sum(0)%2).astype(np.int8)
    stripe=np.zeros((L,L),np.int8);stripe[:3]=1
    seam=check.copy();seam[0,0]=seam[0,-1]=1 # seam contact not wrapping
    assert tuple(wrap(full,L)[0])==(64,3,1,64)
    assert tuple(wrap(check,L)[0])==(1,0,0,0)
    assert tuple(wrap(stripe,L)[0])==(40,1,0,40)
    assert wrap(seam,L)[0,1]==0
    print('wrapping tests passed',flush=True)
def job(args):
    path,cell,files=args;L=int(cell[1:4]);K=int(cell.split('_K')[1])/1000
    with zipfile.ZipFile(path) as z:
        blocks=[]
        for f in sorted(files):
            with np.load(io.BytesIO(z.read(f)),allow_pickle=False) as a:
                ts=a['times']; s=np.unpackbits(a['packed'],axis=-1,bitorder='little').astype(np.int8)
                blocks.append(wrap(s,L).reshape(16,len(ts),4))
        data=np.concatenate(blocks);rep=pd.read_csv(z.open(f'V2/{cell}/replicas.csv'))
    N=L*L;n=len(data)
    archive=rep.pivot(index='replica',columns='t',values='cluster').loc[:,ts].values
    err=np.abs(data[...,0]/N-archive).max()
    w=data[...,1]>0
    # first observed wrapping only: earlier events may have disappeared between observations
    has=w.any(1);first=np.where(has,ts[w.argmax(1)],np.nan)
    summary=pd.DataFrame({'L':L,'K':K,'t':ts,'n':n,'P_any_wrap':w.mean(0),'P_x_wrap':((data[...,1]&1)>0).mean(0),
      'P_y_wrap':((data[...,1]&2)>0).mean(0),'P_same_cluster_both_wrap':data[...,2].mean(0),
      'mean_wrapping_cluster_fraction':data[...,3].mean(0)/N,'mean_largest_cluster_fraction':data[...,0].mean(0)/N,
      'P_first_observed_by_t':np.mean((first[:,None]<=ts[None,:]),axis=0)})
    rr=pd.DataFrame({'L':L,'K':K,'replica':np.repeat(np.arange(n),len(ts)),'t':np.tile(ts,n),'largest_mass':data[...,0].ravel(),'wrap_mask':data[...,1].ravel(),'same_cluster_both':data[...,2].ravel(),'largest_wrapping_mass':data[...,3].ravel()})
    return summary,rr,err
if __name__=='__main__':
    test();path,out=sys.argv[1:3];out=pathlib.Path(out);cells={}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if re.fullmatch(r'V2/L\d+_K\d+/raw/chunk_\d+\.npz',n):
                cell=n.split('/')[1]
                if cell.split('_K')[1] in ['000','300','440','500','600']: cells.setdefault(cell,[]).append(n)
    rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,res in enumerate(pool.map(job,[(path,k,v) for k,v in sorted(cells.items())])):
            rows.append(res)
            if (i+1)%5==0:print(f'{i+1}/{len(cells)} cells',flush=True)
    pd.concat([r[0] for r in rows]).to_csv(out/'p3_wrap_summary.csv',index=False)
    pd.concat([r[1] for r in rows]).to_csv(out/'p3_wrap_replicas.csv.gz',index=False,compression='gzip')
    print('max largest cluster fraction error',max(r[2] for r in rows),flush=True)
