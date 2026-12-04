"""Conditional count arithmetic coding, fixed frequency table and self-describing model header."""
import json, struct
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
from numba import njit

def encode(cdfs, y):
    low=0; high=0xffffffff; pending=0; bits=[]
    for i in range(len(y)):
        c=cdfs[i]; r=high-low+1; tot=int(c[-1]); h=low+r*int(c[y[i]+1])//tot-1; low=low+r*int(c[y[i]])//tot; high=h
        while True:
            if high<0x80000000: b=0
            elif low>=0x80000000: b=1; low-=0x80000000;high-=0x80000000
            elif low>=0x40000000 and high<0xc0000000:
                pending+=1;low-=0x40000000;high-=0x40000000;low*=2;high=high*2+1;continue
            else:break
            bits.append(b)
            for j in range(pending):bits.append(1-b)
            pending=0;low*=2;high=high*2+1
    pending+=1;b=0 if low<0x40000000 else 1;bits.append(b)
    for j in range(pending):bits.append(1-b)
    return np.array(bits,np.uint8)

def decode(cdfs,bits):
    low=0;high=0xffffffff;code=0;pos=0; out=np.empty(len(cdfs),np.int32)
    for j in range(32):
        code=2*code+(int(bits[pos]) if pos<len(bits) else 0);pos+=1
    for i in range(len(out)):
        c=cdfs[i];r=high-low+1;v=((code-low+1)*int(c[-1])-1)//r; y=int(np.searchsorted(c,v,side='right'))-1;out[i]=y
        h=low+r*int(c[y+1])//int(c[-1])-1;low=low+r*int(c[y])//int(c[-1]);high=h
        while True:
            if high<0x80000000: pass
            elif low>=0x80000000:low-=0x80000000;high-=0x80000000;code-=0x80000000
            elif low>=0x40000000 and high<0xc0000000:low-=0x40000000;high-=0x40000000;code-=0x40000000
            else:break
            low*=2;high=high*2+1;code=2*code+(int(bits[pos]) if pos<len(bits) else 0);pos+=1
    return out

def cdf_rows(pred,sigma,N,total):
    edges=(np.arange(N)+.5)*2/N-1
    # output targets are integer counts; regression in signed magnetization units
    c=ndtr((edges[None,:]-pred[:,None])/max(sigma,1e-8))
    p=np.diff(c,axis=1,prepend=0,append=1);p=np.maximum(p,1e-12);p/=p.sum(1,keepdims=True)
    z=np.concatenate([np.zeros((len(p),1)),np.cumsum(p,axis=1)],axis=1)
    c=np.floor(z*(total-N-1)).astype(np.int64)+np.arange(N+2);c[:,-1]=total
    return c,p

def ops(X,kind):
    if kind=='constant':return np.empty((len(X),0),np.float32)
    if kind=='uniform':return X.mean(1,keepdims=True)
    L=int(np.sqrt(X.shape[1]));x=X.reshape(-1,L,L)
    if kind=='checkerboard':return (x*((-1)**np.indices((L,L)).sum(0))).mean((1,2))[:,None]
    if kind=='blocks':return x.reshape(-1,2,L//2,2,L//2).mean((2,4)).reshape(-1,4)
    if kind=='micro':return X
    raise ValueError(kind)

def fitlinear(x,y,ridge=0):
    x=np.asarray(x);y=np.asarray(y)
    if x.shape[1]==0:return np.empty((0,)+y.shape[1:]),y.mean(0)
    if ridge:
        model=Ridge(alpha=ridge,solver='lsqr',tol=1e-5).fit(x,y)
        return model.coef_.T,model.intercept_
    b=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=1e-8)[0];return b[:-1],b[-1]

def pca(X,d,seed=0):
    mu=X.mean(0);A=X-mu
    # exact Gram at fixed-time small training sets; randomized on pooled coding observations
    if len(X)<=512:
        k=min(d,len(X)-1,X.shape[1]);g=A@A.T;e,u=eigh(g,subset_by_index=[len(X)-k,len(X)-1]);e=e[::-1];u=u[:,::-1];w=(A.T@u)/np.sqrt(np.maximum(e,1e-12));return mu,w,e/max(len(X)-1,1)
    _,s,v=randomized_svd(A,n_components=min(d,min(A.shape)-1),n_iter=5,random_state=int(seed)%2**32);return mu,v.T,s*s/(len(X)-1)

def model(kind,X,y,mu=None,W=None,d=1,ridge=0):
    # y in magnetization units, all numerical parameters stored as float32
    arrays={};meta={'family':kind,'dimension':int(d),'precision':'float32'}
    if kind=='persist':pred=X.mean(1)
    else:
        if kind=='pca':arrays['mu']=mu;arrays['W']=W[:,:d];z=(X-mu)@W[:,:d]
        elif kind.startswith('discover_'):
            op=kind[9:];F=ops(X,op);a,b=fitlinear(F,(X-mu)@W[:,:d]);arrays['approx_a']=a;arrays['approx_b']=b;z=F@a+b
        else:z=ops(X,kind)
        a,b=fitlinear(z,y,ridge);arrays['a']=a;arrays['b']=np.atleast_1d(b)
        pred=z@a+b
    arrays['sigma']=np.array([max(np.sqrt(np.mean((y-pred)**2)),1e-6)])
    return meta,{k:np.ascontiguousarray(v,dtype='<f4') for k,v in arrays.items()}

def predict(m,X):
    meta,a=m;kind=meta['family']
    if kind=='persist':return X.mean(1)
    if kind=='pca':z=(X-a['mu'])@a['W']
    elif kind.startswith('discover_'):z=ops(X,kind[9:])@a['approx_a']+a['approx_b']
    else:z=ops(X,kind)
    return z@a['a']+a['b'][0]

def header(m,N,total,n):
    meta,a=m;h={**meta,'N':int(N),'frequency_total':int(total),'n':int(n),'arrays':[(k,list(v.shape)) for k,v in sorted(a.items())]};j=json.dumps(h,sort_keys=True,separators=(',',':')).encode();return b'EMC1'+struct.pack('<I',len(j))+j+b''.join(v.tobytes() for k,v in sorted(a.items()))

def read_header(buf):
    assert buf[:4]==b'EMC1';size=struct.unpack('<I',buf[4:8])[0];h=json.loads(buf[8:8+size]);pos=8+size;a={}
    for k,shape in h['arrays']:
        n=int(np.prod(shape));a[k]=np.frombuffer(buf,dtype='<f4',count=n,offset=pos).reshape(shape);pos+=n*4
    return (h,a),pos

def score(m,X,y,N,total):
    pred=predict(m,X); c,p=cdf_rows(pred,float(m[1]['sigma'][0]),N,total); yy=np.rint((y+1)*N/2).astype(int).clip(0,N);ll=-np.log2(p[np.arange(len(yy)),yy]);return ll,pred,c,yy

def write_code(path,m,X,y,N,total):
    ll,pred,c,yy=score(m,X,y,N,total);hd=header(m,N,total,len(y));bits=encode(c,yy);buf=hd+np.packbits(bits,bitorder='big').tobytes();path.write_bytes(buf)
    # independent reconstruction from bytes and shared X, not encoder CDF
    mm,pos=read_header(path.read_bytes());cc,_=cdf_rows(predict(mm,X),float(mm[1]['sigma'][0]),N,total);got=decode(cc,np.unpackbits(np.frombuffer(buf[pos:],np.uint8)));assert np.array_equal(got,yy),f'round trip failed {path}'
    return dict(header_bits=len(hd)*8,payload_bits=(len(buf)-len(hd))*8,actual_bits=len(buf)*8,ideal_bits=float(ll.sum()),rmse=float(np.sqrt(np.mean((pred-y)**2))),roundtrip=True)
