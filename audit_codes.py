"""Independent decoding of files from saved shared inputs and expected targets."""
import argparse,json
from pathlib import Path
import numpy as np
from codec import read_header,cdf_rows,predict,decode
from engine import unpack

def check_cell(p,lag):
    with np.load(p/'coding_order.npz') as d:order=d['flat_indices'];times=d['times']
    pieces=sorted((p/'test').glob('chunk_*.npz'));chunks=[]
    for f in pieces:
        with np.load(f) as z:alltimes=z['times'];chunks.append(z['packed'])
    data=np.concatenate(chunks);L=int(p.parent.name[1:4]);N=L*L;ok=0
    for f in sorted(p.glob('*.emc')):
        buf=f.read_bytes();m,pos=read_header(buf);meta=m[0];assert meta['N']==N
        start=int(f.stem.rsplit('_short',1)[1]) if '_short' in f.stem else 0
        ii=order[start:start+meta['n']];r=ii//len(times);t=times[ii%len(times)];x=unpack(data[r,np.searchsorted(alltimes,t)],L).astype(np.float32);y=(unpack(data[r,np.searchsorted(alltimes,t+lag)],L)>0).sum(1)
        c,_=cdf_rows(predict(m,x),float(m[1]['sigma'][0]),N,meta['frequency_total']);got=decode(c,np.unpackbits(np.frombuffer(buf[pos:],np.uint8)));assert np.array_equal(y,got),str(f);ok+=1
    return ok
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder');args=ap.parse_args();root=Path(args.folder);lag=json.loads((root/'frozen_config.json').read_text())['lag'];n=0
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        for f in sorted(root.rglob('coding_order.npz')):
            if (f.parent/'DONE.json').exists():n+=check_cell(f.parent,lag);print('decoded',f.parent.relative_to(root),flush=True)
    print(f'Independent byte-level audit passed: {n} files.')
