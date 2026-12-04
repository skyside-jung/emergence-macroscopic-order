"""Deterministic packed checkerboard simulations and exact ring propagation."""
import numpy as np
from numba import njit, prange
from scipy.special import expit

@njit(inline='always')
def rand(s):
    s = s + np.uint64(0x9E3779B97F4A7C15)
    z=s
    z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    z=z^(z>>np.uint64(31))
    return s, float(z>>np.uint64(11))*(1.0/9007199254740992.0)

@njit(parallel=True,cache=True)
def simulate(L, probs, seeds, times, initial):
    R=len(seeds); N=L*L
    out=np.zeros((R,len(times),(N+7)//8),np.uint8)
    for r in prange(R):
        s=seeds[r]; x=np.empty((L,L),np.int8)
        for i in range(L):
            for j in range(L):
                if initial.shape[0]: x[i,j]=initial[r,i,j]
                else:
                    s,u=rand(s); x[i,j]=1 if u<.5 else -1
        a=0
        for t in range(times[-1]+1):
            if t==times[a]:
                for i in range(L):
                    for j in range(L):
                        k=i*L+j
                        if x[i,j]>0: out[r,a,k//8] |= np.uint8(1<<(k%8))
                a+=1
                if a==len(times): break
            for p in range(2):
                for i in range(L):
                    for j in range((p+i)%2,L,2):
                        h=x[(i-1)%L,j]+x[(i+1)%L,j]+x[i,(j-1)%L]+x[i,(j+1)%L]
                        s,u=rand(s); x[i,j]=1 if u<probs[h+4] else -1
    return out

def unpack(a,L):
    return (np.unpackbits(a,axis=-1,count=L*L,bitorder='little').astype(np.int8)*2-1)

def prob(K): return expit(2*K*np.arange(-4,5))

def entropy(p,axis=-1):
    p=np.asarray(p,float); return -np.sum(p*np.log2(np.maximum(p,1e-300)),axis=axis)

def tc_counts(counts,bits):
    p=counts/np.maximum(counts.sum(axis=-1,keepdims=True),1)
    mask=((np.arange(2**bits)[:,None]>>np.arange(bits))&1).astype(float)
    q=p@mask
    return np.sum(-q*np.log2(np.maximum(q,1e-300))-(1-q)*np.log2(np.maximum(1-q,1e-300)),axis=-1)-entropy(p)

def ring(n,K):
    ix=np.arange(2**n); x=2*((ix[:,None]>>np.arange(n))&1)-1
    pairs=[]
    for i in list(range(0,n,2))+list(range(1,n,2)):
        a=ix[(ix&(1<<i))==0]; b=a|(1<<i); q=expit(2*K*(x[a,(i-1)%n]+x[a,(i+1)%n])); pairs.append((a,b,q))
    def sweep(p):
        p=p.copy()
        for a,b,q in pairs:
            m=p[...,a]+p[...,b]; p[...,a]=m*(1-q);p[...,b]=m*q
        return p
    g=np.exp(K*(x*np.roll(x,1,axis=1)).sum(1));g/=g.sum()
    return x,g,sweep

@njit(parallel=True,cache=True)
def clusters(a):
    R,L,_=a.shape; N=L*L; out=np.empty(R,np.int32)
    for r in prange(R):
        seen=np.zeros(N,np.uint8); queue=np.empty(N,np.int32); largest=0
        for k in range(N):
            if seen[k]:continue
            seen[k]=1; queue[0]=k; head=0; tail=1; sign=a[r,k//L,k%L]
            while head<tail:
                u=queue[head];head+=1;i=u//L;j=u%L
                for v in ((i-1)%L*L+j,(i+1)%L*L+j,i*L+(j-1)%L,i*L+(j+1)%L):
                    if not seen[v] and a[r,v//L,v%L]==sign:
                        seen[v]=1;queue[tail]=v;tail+=1
            largest=max(largest,tail)
        out[r]=largest
    return out

def counts(a,b):
    R,L,_=a.shape; v=np.zeros(a.shape,np.int16)
    for i in range(b):
        for j in range(b):v|=(np.roll(a,(-i,-j),(1,2))>0).astype(np.int16)<<(i*b+j)
    return np.bincount((v.astype(np.int64)+np.arange(R)[:,None,None]*2**(b*b)).ravel(),minlength=R*2**(b*b)).reshape(R,-1)

def physical(a):
    R,L,_=a.shape; N=L*L;m=a.mean((1,2));
    d=sorted(set([1,L//4]+[2**k for k in range(1,20) if 2**k<=L//4])); cor={r:((a*np.roll(a,-r,1)).mean((1,2))+(a*np.roll(a,-r,2)).mean((1,2)))/2 for r in d}
    f=np.fft.rfft2(a,axes=(1,2)); power=np.abs(f)**2/N
    # full Fourier multiplicity for rfft columns
    mult=np.ones(L//2+1);mult[1:-1]=2
    q=np.sqrt((2*np.sin(np.pi*np.fft.fftfreq(L)))[:,None]**2+(2*np.sin(np.pi*np.fft.rfftfreq(L)))[None,:]**2)
    p=power*mult; p[:,0,0]=0; den=(p*q).sum((1,2)); length=np.divide(p.sum((1,2)),den,out=np.full(R,np.nan),where=den>0)
    return dict(m=m,abs_m=abs(m),m2=m*m,energy=-2*cor[1],Cquarter=cor[L//4],cluster=clusters(a)/N,nonzero_length=length,**{f'C{r}':v for r,v in cor.items()}), np.stack([f[:,0,0],f[:,1,0],f[:,0,1]],axis=1)/np.sqrt(N)
