"""Translation-averaged spectrum, independent V2, no new simulation."""
import io, sys, zipfile, re
import numpy as np, pandas as pd
from scipy.fft import fft2
from concurrent.futures import ProcessPoolExecutor
def work(args):
    path,cell,files=args
    L=int(cell[1:4]); K=int(cell.split('_K')[1])/1000
    with zipfile.ZipFile(path) as z:
        sums=[]
        for name in sorted(files):
            with np.load(io.BytesIO(z.read(name))) as a:
                t=a['times']
                s=np.unpackbits(a['packed'],axis=-1,bitorder='little').reshape(16,len(t),L,L).astype('float32')*2-1
                p=abs(fft2(s,axes=(-2,-1)))**2/L**4
                sums.append(p.mean(0,dtype='float64'))
        p=np.mean(sums,axis=0)
        # symmetrize under inversion only (automatic for real spins). no isotropy assumption.
        m2=p[:,0,0].copy(); tr=p.sum(axis=(-2,-1)); p[:,0,0]=0
        second=p.max(axis=(-2,-1)); kx=p[:,1,0]; ky=p[:,0,1]
        d=pd.DataFrame(dict(L=L,K=K,t=t,m2_fft=m2,trace=tr,nonzero_max=second,gap_abs=m2-second,gap_relative=1-second/m2,kx=kx,ky=ky))
        # independent half-sample estimates as diagnostic, not formal confidence limits
        for i,ps in enumerate([np.mean(sums[:4],0),np.mean(sums[4:],0)]):
            v=ps[:,0,0].copy();ps[:,0,0]=0
            d[f'm2_half{i+1}']=v; d[f'gap_half{i+1}']=1-ps.max(axis=(-2,-1))/v
        return d
if __name__=='__main__':
    path,out=sys.argv[1:]
    cells={}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if re.fullmatch(r'V2/L\d+_K\d+/raw/chunk_\d+\.npz',n):
                cell=n.split('/')[1]
                if int(cell.split('_K')[1]) in (300,440,500,600): cells.setdefault(cell,[]).append(n)
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(work,[(path,k,v) for k,v in sorted(cells.items())]))
    pd.concat(result).to_csv(out,index=False)
