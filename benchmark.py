"""Hardware benchmark; does not generate any confirmatory seeds or files."""
import time, json, argparse, itertools, os
from pathlib import Path
import numpy as np
from numba import set_num_threads,config as nc
from threadpoolctl import threadpool_limits
import engine as E
from run_all import config_profile,grid,horizon,ROOT

def totals(c):
    cells={(L,K):c['dense_horizon'] for L,K in itertools.product(c['dense_sizes'],c['couplings'])}
    for L,K in itertools.product(c['focused_sizes'],sorted(set(c['focused_K'])|{0.0})):cells[L,K]=max(cells.get((L,K),0),horizon(c,L))
    updates={};raw={};nr=c['train_n']+c['dev_n']+c['test_n'];rep=c['learning_repeats']
    for name,items in [('V2',[(L,K,c['physical_n'],h,0) for (L,K),h in cells.items()]),('V3_V5',[(L,K,nr*rep,horizon(c,L),c['lag']) for L,K in itertools.product(c['focused_sizes'],c['focused_K'])]),('V4',[(L,K,nr*rep,c['coding_horizon'],c['lag']) for L,K in itertools.product(c['coding_sizes'],c['coding_K'])])]:
        u=0;b=0
        for L,K,n,h,lag in items:
            t=grid(L,h);ns=len(set(t)|set(t+lag));u+=0 if K==0 else n*L*L*(h+lag);b+=n*ns*((L*L+7)//8)
        updates[name]=u;raw[name]=b
    # extra independent oracle and V4 transfer simulation cost not included in base; estimate separately
    updates['oracle']=sum(c['oracle_cases_per_cell']*c['oracle_continuations']*c['lag']*L*L for L,K in itertools.product(c['focused_sizes'],c['focused_K']))
    updates['V4_transfer']=sum(c['test_n']*rep*(c['coding_horizon']+c['lag'])*L*L*(2+sum(k in c['coding_K'] for k in [.30,.44,.50])+(L!=min(c['coding_sizes']))) for L in c['coding_sizes']) if .60 in c['coding_K'] else 0
    return dict(updates=updates,packed_snapshot_bytes_uncompressed=raw,base_cells=len(cells),learning_cells=len(c['focused_sizes'])*len(c['focused_K'])*rep,coding_cells=len(c['coding_sizes'])*len(c['coding_K'])*rep)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=4);ap.add_argument('--config',default=str(ROOT/'config.json'));args=ap.parse_args();base=json.loads(Path(args.config).read_text());set_num_threads(min(args.threads,nc.NUMBA_NUM_THREADS));rates=[]
    for L in [16,64,128]:
        n=16;sweeps=128;ss=np.random.default_rng(99113+L).integers(0,2**64-1,n,dtype=np.uint64);empty=np.empty((0,L,L),np.int8);E.simulate(L,E.prob(.44),ss,np.array([0,1],np.int64),empty)
        t=time.perf_counter();E.simulate(L,E.prob(.44),ss,np.array([0,sweeps],np.int64),empty);dt=time.perf_counter()-t;rate=n*L*L*sweeps/max(dt,1e-9);rates.append(dict(L=L,seconds=dt,spin_updates_per_second=rate));print('L',L,'updates/s',round(rate),flush=True)
    rate=min(r['spin_updates_per_second'] for r in rates);report=dict(threads=min(args.threads,nc.NUMBA_NUM_THREADS),cpu_count=os.cpu_count(),benchmarks=rates,profiles={})
    for profile in ['core','full']:
        c=config_profile(base,profile);t=totals(c);t['rough_simulation_hours_only']=sum(t['updates'].values())/rate/3600;t['packed_GiB_base_only']=sum(t['packed_snapshot_bytes_uncompressed'].values())/2**30;report['profiles'][profile]=t;print(profile,json.dumps(t,indent=2),flush=True)
    (ROOT/'benchmark_report.json').write_text(json.dumps(report,indent=2));print('Simulation-only extrapolation; excludes PCA, bootstrap, coding, compression, I/O, and memory effects. No completion-time guarantee.')
