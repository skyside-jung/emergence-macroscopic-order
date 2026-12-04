"""Fast mathematical regression checks, independent of research streams."""
import numpy as np
from numba import set_num_threads,config
from scipy.special import expit
import engine as E, codec as C
from threadpoolctl import threadpool_limits

def run():
    set_num_threads(min(4,config.NUMBA_NUM_THREADS));r=np.random.default_rng(77501)
    x,g,sw=E.ring(6,.75);p=np.full(64,1/64)
    for _ in range(30):p=sw(p)
    assert abs(E.tc_counts(p,6)-2.171818793610652)<1e-10
    assert np.max(abs(sw(g)-g))<1e-12
    # 4x4 periodic Gibbs distribution versus independent conditional heat-bath runs
    L=4;N=16;ix=np.arange(2**N);x=(2*((ix[:,None]>>np.arange(N))&1)-1).reshape(-1,L,L);m=abs(x.mean((1,2)));en=-(x*np.roll(x,-1,1)+x*np.roll(x,-1,2)).mean((1,2))
    for K in [.0,.25,.40]:
        w=np.exp(-K*N*en);w/=w.sum();n=4096;s=r.integers(0,2**64-1,n,dtype=np.uint64);a=E.simulate(L,E.prob(K),s,np.array([0,500],np.int64),np.empty((0,L,L),np.int8));z=E.unpack(a[:,1],L).reshape(n,L,L);assert np.array_equal(a[:8],E.simulate(L,E.prob(K),s[:8],np.array([0,500],np.int64),np.empty((0,L,L),np.int8)))
        for name,obs,v in [('abs_m',abs(z.mean((1,2))),m),('energy',-(z*np.roll(z,-1,1)+z*np.roll(z,-1,2)).mean((1,2)),en)]:
            exact=w@v;se=obs.std(ddof=1)/np.sqrt(n);zz=(obs.mean()-exact)/se;assert abs(zz)<4.5,(K,name,zz);print(f'L4 K={K} {name}: exact={exact:.6f} MC={obs.mean():.6f} z={zz:.3f}')
    for N in [64,256,1024,4096]:
        pred=r.uniform(-1.1,1.1,300);y=r.integers(0,N+1,300);cdf,p=C.cdf_rows(pred,.09,N,2**20);assert np.all(np.diff(cdf,axis=1)>0);assert np.array_equal(C.decode(cdf,C.encode(cdf,y)),y)
    print('PASS: exact ring, lattice equilibrium, deterministic chunks, integer frequencies and arithmetic coding.')
if __name__=='__main__':
    with threadpool_limits(limits=4):run()
