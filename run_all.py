from pathlib import Path
import os, sys, json, argparse, hashlib, time, platform, shutil, itertools, math
from datetime import datetime, timezone
import numpy as np, pandas as pd
from scipy.linalg import eigh
from scipy.stats import ttest_rel
from scipy.special import expit
from numba import set_num_threads, config as nc
from threadpoolctl import threadpool_limits
import engine as E, codec as C
ROOT=Path(__file__).resolve().parent

def stamp():return datetime.now(timezone.utc).isoformat()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def save(p,**kw):
    q=p.with_name(p.name+'.tmp');p.parent.mkdir(parents=True,exist_ok=True)
    with q.open('wb') as f:np.savez_compressed(f,**kw)
    q.replace(p)
def csv(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');pd.DataFrame(rows).to_csv(q,index=False);q.replace(p)
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(1<<20),b''):h.update(a)
    return h.hexdigest()
def rng(c,*keys):return np.random.default_rng(np.random.SeedSequence([c['master_seed'],*map(int,keys)]))
def seeds(c,n,*keys):return rng(c,*keys).integers(0,2**64-1,n,dtype=np.uint64)
def kk(k):return round(1000*k)
def tag(L,K):return f'L{L:03d}_K{kk(K):03d}'
def grid(L,h):
    a={t for t in [0,1,2,4,6,8,12,16,24,32] if t<=h};t=32
    while t<h:
        t=max(t+1,round(t*1.25));a.add(min(t,h))
    a|={int(v*L*L) for v in [.01,.02,.04,.08,.16,.32,.64,1,2,4] if int(v*L*L)<=h};return np.array(sorted(a|{h}),int)
def horizon(c,L):return min(max(c['dense_horizon'],4*L*L),c['focused_horizon_cap'])
def done(p):return (p/'DONE.json').exists()
def complete(p):dump(p/'DONE.json',{'completed':stamp()})
def simulate(c,p,L,K,n,times,keys,initial=None):
    p.mkdir(parents=True,exist_ok=True);times=np.array(sorted(set(map(int,times))),np.int64);ss=seeds(c,n,*keys);parts=[]
    for start in range(0,n,c['chunk']):
        end=min(n,start+c['chunk']);f=p/f'chunk_{start:05d}.npz';parts.append(f)
        if f.exists():
            with np.load(f) as z:
                assert np.array_equal(z['seeds'],ss[start:end]) and np.array_equal(z['times'],times),'checkpoint mismatch'
            continue
        a=np.empty((0,L,L),np.int8) if initial is None else initial[start:end]
        if K==0 and initial is None:
            x=np.stack([np.random.default_rng(int(seed)).integers(0,256,(len(times),(L*L+7)//8),dtype=np.uint8) for seed in ss[start:end]])
        else:x=E.simulate(L,E.prob(K),ss[start:end],times,a)
        save(f,packed=x,seeds=ss[start:end],times=times)
        print(f'  {p.name} {start+1}-{end}/{n}',flush=True)
    return np.concatenate([np.load(f)['packed'] for f in parts],axis=0)
def at(data,times,t,L):return E.unpack(data[:,np.searchsorted(times,t)],L).reshape(len(data),L*L).astype(np.float32)
def distribution(p,x):
    q=p@((x+1)/2);hs=E.entropy(np.stack([q,1-q],axis=-1)).sum();hj=E.entropy(p);w=0
    for i in range(0,x.shape[1],2):
        idx=((x[:,i:i+2]+1)//2)@np.array([1,2]);pr=np.bincount(idx,weights=p,minlength=4);w+=E.tc_counts(pr,2)
    return float(hs),float(hj),float(hs-hj),float(w),float(hs-hj-w)
def V1(c,out):
    x,g,sw=E.ring(6,.75);q=np.ones(64)/64
    for _ in range(30):q=sw(q)
    expected=distribution(q,x)[2];assert abs(expected-2.17182)<1e-5;dump(out/'V1'/'benchmark.json',dict(N=6,K=.75,sweeps=30,TC=expected,reference=2.17182))
    for n,K in itertools.product(c['ring_sizes'],c['couplings']):
        p=out/'V1'/tag(n,K)
        if done(p):continue
        p.mkdir(parents=True,exist_ok=True);x,g,sweep=E.ring(n,K);S=len(x);rows=[];check=np.max(abs(sweep(g)-g));assert check<1e-11
        ts=set(t for t in c['exact_mi_times'] if t<=c['ring_horizon']);tm=None
        if n<=c['exact_mi_max_n']:
            tm=np.empty(S)
            for start in range(0,S,32):
                ix=np.arange(start,min(S,start+32));A=np.zeros((len(ix),S));A[np.arange(len(ix)),ix]=1;tm[ix]=E.entropy(sweep(A))
        for init in ['independent','plus','mixed']:
            a=np.ones(S)/S if init=='independent' else np.eye(1,S,S-1).ravel()
            if init=='mixed':a[0]=a[-1]=.5
            for t in range(c['ring_horizon']+1):
                hs,hj,tc,w,b=distribution(a,x);assert abs(a.sum()-1)<1e-10 and a.min()>=0 and tc>=-1e-10 and b>=-1e-10
                if init!='plus':assert np.max(abs(a-a[::-1]))<1e-10
                mi=float(E.entropy(sweep(a))-a@tm) if tm is not None and t in ts else np.nan
                rows.append(dict(N=n,K=K,initial=init,t=t,Hsum=hs,Hjoint=hj,TC=tc,within_TC=w,between_TC=b,abs_m=a@abs(x.mean(1)),TV_gibbs=abs(a-g).sum()/2,MI_lag1=mi,MI_status='computed' if np.isfinite(mi) else 'omitted_size' if t in ts else 'not_scheduled',stationary_error=check))
                if n==6 and abs(K-.75)<1e-8 and t==30 and init=='independent':assert abs(tc-2.17182)<1e-5
                a=sweep(a)
        csv(p/'exact.csv',rows);complete(p);print('V1',n,K,flush=True)

def bootidx(c,n,number,*keys):return rng(c,*keys).integers(n,size=(number,n))
def ci(a):return np.quantile(a,[.025,.975])
def V2(c,out):
    cells={(L,K):c['dense_horizon'] for L,K in itertools.product(c['dense_sizes'],c['couplings'])}
    for L,K in itertools.product(c['focused_sizes'],sorted(set(c['focused_K'])|{0.0})):cells[L,K]=max(cells.get((L,K),0),horizon(c,L))
    for (L,K),h in sorted(cells.items()):
        p=out/'V2'/tag(L,K)
        if done(p):continue
        times=grid(L,h);n=c['physical_n'];data=simulate(c,p/'raw',L,K,n,times,[2,L,kk(K)])
        rows=[];agg=[];bc2=[];bc3=[];idx=bootidx(c,n,c['physical_bootstrap'],20,L,kk(K));weights=np.stack([np.bincount(i,minlength=n) for i in idx]).astype(float)
        for j,t in enumerate(times):
            x=E.unpack(data[:,j],L).reshape(n,L,L);obs,amp=E.physical(x);a=E.counts(x,2);b=E.counts(x,3);bc2.append(a);bc3.append(b)
            for r in range(n):rows.append(dict(L=L,K=K,t=t,replica=r,**{k:v[r] for k,v in obs.items()}))
            rec=dict(L=L,K=K,t=t)
            for k,v in obs.items():
                rec[k]=np.nanmean(v);sample=v[idx];good=np.isfinite(sample);means=np.divide(np.nansum(sample,axis=1),good.sum(1),out=np.full(len(sample),np.nan),where=good.sum(1)>0);rec[k+'_lo'],rec[k+'_hi']=np.nanquantile(means,[.025,.975]) if np.any(np.isfinite(means)) else (np.nan,np.nan)
            for z,bits in [(a,4),(b,9)]:
                key=f'TC{bits}';rec[key]=E.tc_counts(z.sum(0),bits);rec[key+'_lo'],rec[key+'_hi']=ci(E.tc_counts(weights@z,bits));rec[key+'_half1']=E.tc_counts(z[:n//2].sum(0),bits);rec[key+'_half2']=E.tc_counts(z[n//2:].sum(0),bits);rec[key+'_occupied']=int(np.count_nonzero(z.sum(0)))
            S=np.mean(abs(amp-amp.mean(0))**2,axis=0);ratio=S[0]/np.mean(S[1:]) if np.mean(S[1:])>0 else np.nan;rec['xi2']=np.sqrt(ratio-1)/(2*np.sin(np.pi/L)) if ratio>=1 else np.nan;rec.update(S0=S[0],Skx=S[1],Sky=S[2]);bm=weights@amp/n;bs=weights@abs(amp)**2/n-abs(bm)**2;den=bs[:,1:].mean(1);br=np.divide(bs[:,0],den,out=np.full(len(den),np.nan),where=den>0);bl=np.sqrt(np.where(br>=1,br-1,np.nan))/(2*np.sin(np.pi/L));rec['xi2_defined_fraction']=np.isfinite(bl).mean();rec['xi2_lo'],rec['xi2_hi']=np.nanquantile(bl,[.025,.975]) if np.any(np.isfinite(bl)) else (np.nan,np.nan);agg.append(rec)
        csv(p/'replicas.csv',rows);csv(p/'summary.csv',agg);save(p/'block_counts.npz',times=times,counts2=np.array(bc2),counts3=np.array(bc3));complete(p);print('V2',L,K,flush=True)

def latent(mu,W,a,b,x):
    z=(a-mu)@W;zf=(b-mu)@W;A,B=C.fitlinear(z,zf);return ((x-mu)@W@A+B)@W.mean(0)+mu.mean()
def pcametrics(mu,W,e,x):
    w=W[:,0];align=abs(w.sum())/np.sqrt(len(w));xc=x-mu;var=np.sum((xc@w)**2)/max(np.sum(xc**2),1e-12);gap=(e[0]-e[1])/max(e[0],1e-12) if len(e)>1 else np.nan
    return align,var,gap

def crossing(times,mask):
    for j in range(len(times)-1):
        if mask[j] and mask[j+1]:return dict(t=int(times[j]),lower=int(times[j-1]) if j else 0,confirm=int(times[j+1]),status='confirmed')
    return dict(t=np.nan,lower=int(times[-2] if mask[-1] and len(times)>1 else times[-1]),confirm=np.nan,status='terminal_ambiguous' if mask[-1] else 'right_censored')
def timings(c,times,vals):
    out=[]
    for name,(ct,mt,far,al,var,sk) in c['thresholds'].items():
        Cmask=vals[:,0]>=ct;Omask=(vals[:,1]>=mt)&(vals[:,2]>=far);Emask=(vals[:,3]>=al)&(vals[:,4]>=var)&(vals[:,5]>=sk)&(vals[:,6]>0);strong=Emask&(vals[:,7]>=sk)&(vals[:,8]>0)
        row={'threshold':name}
        for k,m in [('C',Cmask),('O',Omask),('E',Emask),('Estrong',strong)]:row.update({k+'_'+a:b for a,b in crossing(times,m).items()})
        row['E_available']=row['E_confirm']+c['lag'] if np.isfinite(row['E_confirm']) else np.nan;out.append(row)
    return out

def analyse_rep(c,p,L,K,rep,times,alltimes,tr,dv,te):
    n=len(te);idx=bootidx(c,n,c['physical_bootstrap'],30,L,kk(K),rep);rows=[];err=[];V=[];counts=[];bootN=c['refit_bootstrap_per_cell']//c['learning_repeats'];rb=rng(c,31,L,kk(K),rep);tridx=rb.integers(len(tr),size=(bootN,len(tr)));teidx=rb.integers(n,size=(bootN,n));inner=rb.integers(n,size=(c['inner_bootstrap'],n));bootvals=[];gainseries=[];perseries=[];online=[];prior=None;oracle_idx=np.linspace(0,len(times)*n-1,min(max(1,c['oracle_cases_per_cell']//c['learning_repeats']),len(times)*n),dtype=int);oracle=[]
    for j,t in enumerate(times):
        a=at(tr,alltimes,t,L);b=at(tr,alltimes,t+c['lag'],L);x=at(te,alltimes,t,L);y=at(te,alltimes,t+c['lag'],L).mean(1);xd=at(dv,alltimes,t,L);yd=at(dv,alltimes,t+c['lag'],L).mean(1);N=L*L
        mu,W,e=C.pca(a,max(2,max(c['dimensions'])));al,var,gap=pcametrics(mu,W,e,x);p0=np.full(n,b.mean());persist=x.mean(1);base=(y-p0)**2;per=(y-persist)**2;pred=latent(mu,W[:,:1],a,b,x);loss=(y-pred)**2;gain=base-loss;pg=per-loss;lo,hi=ci(gain[idx].mean(1));plo,phi=ci(pg[idx].mean(1));skill=1-loss.mean()/max(base.mean(),1e-15);pskill=1-loss.mean()/max(per.mean(),1e-15);gainseries.append(gain);perseries.append(pg)
        ar=x.reshape(n,L,L).astype(np.int8);co=E.counts(ar,2);counts.append(co);far=((ar*np.roll(ar,L//4,1)).mean((1,2))+(ar*np.roll(ar,L//4,2)).mean((1,2)))/2;m=abs(x.mean(1));tc=E.tc_counts(co.sum(0),4);V.append([tc,m.mean(),far.mean(),al,var,skill,lo,pskill,plo]);
        r=rng(c,32,L,kk(K),rep,int(t));null=a.copy()
        for col in range(N):r.shuffle(null[:,col])
        nm,nw,ne=C.pca(null,2);na,nv,_=pcametrics(nm,nw,ne,x);rw=r.normal(size=N);rw/=np.linalg.norm(rw);rv=np.sum(((x-mu)@rw)**2)/max(np.sum((x-mu)**2),1e-12)
        for budget in sorted(set(min(v,len(a)) for v in c['training_budgets'])):
            mm,ww,ee=C.pca(a[:budget],2);aa,vv,gg=pcametrics(mm,ww,ee,x);bp=latent(mm,ww[:,:1],a[:budget],b[:budget],x);bl=np.mean((bp-y)**2);bm0=np.mean((y-b[:budget].mean())**2);rows.append(dict(L=L,K=K,rep=rep,t=t,budget=budget,alignment=aa,variance=vv,gap=gg,eigen1=ee[0],eigen2=ee[1],angle_deg=np.degrees(np.arccos(np.clip(aa,0,1))),null_alignment=na,null_variance=nv,random_alignment=abs(rw.sum())/np.sqrt(N),random_variance=rv,TC=tc,abs_m=m.mean(),far=far.mean(),skill=1-bl/max(bm0,1e-15),persist_skill=1-bl/max(per.mean(),1e-15)))
        preds={'mean':p0,'persist':persist,'latent1':pred};aY=b.mean(1);trainpred={'mean':np.full(len(a),b.mean()),'persist':a.mean(1),'latent1':latent(mu,W[:,:1],a,b,a)};dims={}
        for kind in ['uniform','micro']:
            mod=C.model(kind,a,aY,ridge=10 if kind=='micro' else 0);preds[kind]=C.predict(mod,x);trainpred[kind]=C.predict(mod,a)
        for fam in ['latent','supervised']:
            cand=[]
            for d in c['dimensions']:
                d=min(d,W.shape[1]);w=W[:,:d]
                if fam=='latent':pdv=latent(mu,w,a,b,xd);pt=latent(mu,w,a,b,x);pa=latent(mu,w,a,b,a)
                else:mod=C.model('pca',a,aY,mu,W,d);pdv=C.predict(mod,xd);pt=C.predict(mod,x);pa=C.predict(mod,a)
                cand.append((np.mean((yd-pdv)**2),d,pt,pa))
            devloss,dd,pt,pa=min(cand,key=lambda z:(z[0],z[1]));preds[fam+'_selected']=pt;trainpred[fam+'_selected']=pa;dims[fam+'_selected']=(dd,devloss)
        for k,v in preds.items():
            for i in range(n):err.append(dict(L=L,K=K,rep=rep,t=t,replica=i,model=k,actual=y[i],prediction=v[i],mse=(y[i]-v[i])**2,selected_dimension=dims.get(k,(np.nan,np.nan))[0],development_mse=dims.get(k,(np.nan,np.nan))[1]))
        # Conditional microscopic oracle on a fixed evenly spaced subset of trajectory/time pairs.
        for flat in oracle_idx[(oracle_idx//n)==j]:
            i=int(flat%n);R=c['oracle_continuations'];ini=np.repeat(ar[i:i+1],R,axis=0);ss=seeds(c,R,33,L,kk(K),rep,int(t),i);z=E.unpack(E.simulate(L,E.prob(K),ss,np.array([c['lag']],np.int64),ini)[:,0],L);mcs=z.mean(1);hist=np.bincount(np.rint((mcs+1)*N/2).astype(int),minlength=N+1);target=int(round((y[i]+1)*N/2));pr=(hist[target]+.5)/(R+.5*(N+1));oracle.append(dict(t=t,replica=i,model='oracle',actual=y[i],prediction=mcs.mean(),mse=(mcs.mean()-y[i])**2,MC_SE=mcs.std(ddof=1)/np.sqrt(R),logloss=-np.log2(pr)))
            for k,v in preds.items():
                sigma=max(np.sqrt(np.mean((aY-trainpred[k])**2)),1e-6);_,prob=C.cdf_rows(np.array([v[i]]),sigma,N,c['frequency_total']);oracle.append(dict(t=t,replica=i,model=k,actual=y[i],prediction=v[i],mse=(v[i]-y[i])**2,MC_SE=np.nan,logloss=-np.log2(prob[0,target])))
        # Secondary replay: training target for prior pair is available now, current targets are not used in fitting.
        old=[u for u in times[:j] if u+c['lag']<=t]
        if len(old):
            u=old[-1];aa=at(tr,alltimes,u,L);bb=at(tr,alltimes,u+c['lag'],L);op=latent(mu,W[:,:1],aa,bb,x);ob=(y-bb.mean())**2;og=ob-(y-op)**2;ol=ci(og[idx].mean(1))[0];online.append([al,var,1-np.mean((y-op)**2)/max(ob.mean(),1e-15),ol])
        else:online.append([al,var,np.nan,np.nan])
        # Joint trajectory bootstrap: refit PCA1 and latent predictor, reuse bootstrap indices over all times.
        bv=[];A=a.astype(np.float64);B=b.astype(np.float64);X=x.astype(np.float64)
        # Exact kernel algebra for PCA1 refits.  All dot products shared across resamples.
        G=A@A.T;BA=B@A.T;XA=X@A.T;xx=np.sum(X*X,axis=1);am=A.mean(1);bm=B.mean(1)
        for ids,ii in zip(tridx,teidx):
            g=G[np.ix_(ids,ids)];gm=g.mean();g=g-g.mean(0)[None,:]-g.mean(1)[:,None]+gm
            ee,uu=eigh(g,subset_by_index=[len(ids)-1,len(ids)-1]);u=uu[:,0];alpha=np.bincount(ids,weights=(u-u.mean())/np.sqrt(max(ee[0],1e-12)),minlength=len(A))
            ga=G@alpha;off=ga[ids].mean();za=ga[ids]-off;zb=(BA@alpha)[ids]-off;zx=(XA@alpha)[ii]-off
            slope,inter=np.linalg.lstsq(np.column_stack([za,np.ones(len(za))]),zb,rcond=None)[0];wm=am@alpha;pp=(slope*zx+inter)*wm+am[ids].mean()
            yy=y[ii];bs=(yy-bm[ids].mean())**2;ps=(yy-persist[ii])**2;ls=(yy-pp)**2;gg=bs-ls;pg2=ps-ls
            aa2=abs(wm)*np.sqrt(N);den=np.sum(xx[ii]-2*XA[np.ix_(ii,ids)].mean(1)+gm);vv2=np.sum(zx*zx)/max(den,1e-12)
            bv.append([E.tc_counts(co[ii].sum(0),4),m[ii].mean(),far[ii].mean(),aa2,vv2,1-ls.mean()/max(bs.mean(),1e-15),ci(gg[inner].mean(1))[0],1-ls.mean()/max(ps.mean(),1e-15),ci(pg2[inner].mean(1))[0]])
        bootvals.append(bv)
    V=np.array(V);tt=timings(c,times,V);on=np.array(online);criteria=c['thresholds']['primary'];o=crossing(times,(on[:,0]>=criteria[3])&(on[:,1]>=criteria[4])&(on[:,2]>=criteria[5])&(on[:,3]>0));next(r for r in tt if r['threshold']=='primary').update(online_confirm_available=o['confirm']+c['lag'] if np.isfinite(o['confirm']) else np.nan,online_t=o['t'],online_status=o['status'])
    boot=[]
    for k,arr in enumerate(np.array(bootvals).transpose(1,0,2)):
        for rec in timings(c,times,arr):boot.append(dict(L=L,K=K,rep=rep,bootstrap=k,**rec))
    csv(p/'representation.csv',rows);csv(p/'predictions.csv',err);csv(p/'oracle.csv',oracle);csv(p/'timing.csv',[dict(L=L,K=K,rep=rep,**r) for r in tt]);csv(p/'timing_bootstrap.csv',boot)
    # Simultaneous max-statistic band for paired loss gain; skill band via bootstrap ratio.
    gains=np.array(gainseries);pers=np.array(perseries);vrows=[];predf=pd.DataFrame(err)
    for modelbase,gs in [('mean',gains),('persist',pers)]:
        bm=np.stack([predf[(predf.t==t)&(predf.model==modelbase)].mse.to_numpy() for t in times]);skill=gs.mean(1)/np.maximum(bm.mean(1),1e-15);bs=gs[:,idx].mean(2)/np.maximum(bm[:,idx].mean(2),1e-15);sd=bs.std(1,ddof=1);crit=np.quantile(np.max(abs(bs-skill[:,None])/np.maximum(sd[:,None],1e-12),axis=0),.95)
        for j,t in enumerate(times):vrows.append(dict(t=t,baseline=modelbase,skill=skill[j],simultaneous_lo=skill[j]-crit*sd[j],simultaneous_hi=skill[j]+crit*sd[j]))
    csv(p/'skill_bands.csv',vrows);save(p/'timing_inputs.npz',times=times,metrics=V,block_counts=np.array(counts),online=on,boot_metrics=np.array(bootvals));complete(p)

def V3V5(c,out):
    for L,K in itertools.product(c['focused_sizes'],c['focused_K']):
        times=grid(L,horizon(c,L));alltimes=np.array(sorted(set(times)|set(times+c['lag'])))
        for rep in range(c['learning_repeats']):
            p=out/'V3_V5'/tag(L,K)/f'rep{rep}'
            if done(p):continue
            tr=simulate(c,p/'train',L,K,c['train_n'],alltimes,[3,L,kk(K),rep,0]);dv=simulate(c,p/'dev',L,K,c['dev_n'],alltimes,[3,L,kk(K),rep,1]);te=simulate(c,p/'test',L,K,c['test_n'],alltimes,[3,L,kk(K),rep,2]);analyse_rep(c,p,L,K,rep,times,alltimes,tr,dv,te);print('V3/V5',L,K,rep,flush=True)

def pooled(data,alltimes,times,L,lag):
    # trajectory-major ordering, then physical time
    ix=np.searchsorted(alltimes,times);jx=np.searchsorted(alltimes,times+lag)
    X=E.unpack(data[:,ix],L).reshape(-1,L*L).astype(np.float32);Y=E.unpack(data[:,jx],L).reshape(-1,L*L).mean(1).astype(np.float32);return X,Y

def balanced_order(n,nt):
    i=np.arange(n);return np.concatenate([i*nt+(np.floor(i*nt/n).astype(int)+j)%nt for j in range(nt)])

def fit_coding(c,p,L,K,rep,times,alltimes,tr,dv,te):
    lag=c['lag'];N=L*L;F=c['frequency_total'];a,y=pooled(tr,alltimes,times,L,lag);d,dy=pooled(dv,alltimes,times,L,lag);x,xy=pooled(te,alltimes,times,L,lag);mu,W,ev=C.pca(a,max(c['dimensions']),int(seeds(c,1,41,L,kk(K),rep)[0]%np.uint64(2**32)));candidates={};rows=[]
    # development score includes identical header convention; no test selection.
    ndev=min(len(d),max(c['coding_lengths']));di=balanced_order(len(dv),len(times))[:ndev];d0=d[di];dy0=dy[di];order=balanced_order(len(te),len(times));x=x[order];xy=xy[order];save(p/'coding_order.npz',flat_indices=order,times=times)
    for kind in ['constant','persist','uniform','micro','pca','discover_constant','discover_uniform','discover_checkerboard','discover_blocks']:
        for dim in (c['dimensions'] if kind=='pca' or kind.startswith('discover_') else [1]):
            m=C.model(kind,a,y,mu,W,dim,10 if kind=='micro' else 0);name=f'{kind}_d{dim}';ll,_,_,_=C.score(m,d0,dy0,N,F);score=float(ll.sum())+8*len(C.header(m,N,F,ndev));candidates[name]=(m,score);rows.append(dict(model=name,development_n=ndev,development_ideal_bits=float(ll.sum()),development_total_estimate=score))
    discovered=[k for k in candidates if k.startswith('discover_') or k.startswith('pca_')];winner=min(discovered,key=lambda k:(candidates[k][1],k));dense=min([k for k in discovered if k.startswith('pca_')],key=lambda k:(candidates[k][1],k));selected=['constant_d1','persist_d1','uniform_d1','micro_d1',dense,winner];selected=list(dict.fromkeys(selected));csv(p/'development.csv',rows)
    models={k:candidates[k][0] for k in selected};modeldir=p/'models';modeldir.mkdir(exist_ok=True)
    for k,m in models.items():(modeldir/(k+'.bin')).write_bytes(C.header(m,N,F,0))
    dump(p/'selection.json',dict(discovered=winner,dense=dense,benchmark='uniform_d1',selection_target='development ideal bits + exact header bits',selected=selected))
    test=[];errors=[];short=[];lengths=sorted(set(min(v,len(x)) for v in c['coding_lengths']));nshort=min(lengths)
    for k,m in models.items():
        for length in lengths:
            f=p/f'{k}_{length}.emc';r=C.write_code(f,m,x[:length],xy[:length],N,F);test.append(dict(L=L,K=K,rep=rep,model=k,n=length,**r))
        # separate short records: 128 observations or smoke equivalent; each header charged
        for j in range(0,min(len(x),max(lengths)),nshort):
            end=min(j+nshort,min(len(x),max(lengths)));r=C.write_code(p/f'{k}_short{j:05d}.emc',m,x[j:end],xy[j:end],N,F);short.append(dict(model=k,start=j,n=end-j,**r))
        ll,pr,_,_=C.score(m,x[:max(lengths)],xy[:max(lengths)],N,F)
        for j in range(len(pr)):errors.append(dict(model=k,replica=int(order[j]//len(times)),t=int(times[order[j]%len(times)]),actual=xy[j],prediction=pr[j],logloss=ll[j],mse=(pr[j]-xy[j])**2))
    csv(p/'coding.csv',test);csv(p/'short_records.csv',short);csv(p/'prediction.csv',errors);complete(p)

def V4(c,out):
    for L,K in itertools.product(c['coding_sizes'],c['coding_K']):
        times=grid(L,c['coding_horizon']);alltimes=np.array(sorted(set(times)|set(times+c['lag'])))
        for rep in range(c['learning_repeats']):
            p=out/'V4'/tag(L,K)/f'rep{rep}'
            if done(p):continue
            tr=simulate(c,p/'train',L,K,c['train_n'],alltimes,[4,L,kk(K),rep,0]);dv=simulate(c,p/'dev',L,K,c['dev_n'],alltimes,[4,L,kk(K),rep,1]);te=simulate(c,p/'test',L,K,c['test_n'],alltimes,[4,L,kk(K),rep,2]);fit_coding(c,p,L,K,rep,times,alltimes,tr,dv,te);print('V4',L,K,rep,flush=True)
    # Independent transfer samples, no retraining source model; local comparator from frozen V4 fit.
    if .60 not in c['coding_K']:return
    for L,rep in itertools.product(c['coding_sizes'],range(c['learning_repeats'])):
        src=out/'V4'/tag(L,.60)/f'rep{rep}';sel=json.loads((src/'selection.json').read_text());times=grid(L,c['coding_horizon']);alltimes=np.array(sorted(set(times)|set(times+c['lag'])))
        for K,initial in [(k,'independent') for k in [.30,.44,.50] if k in c['coding_K']]+[(.60,'plus'),(.60,'mixed')]:
            p=out/'V4_transfer'/tag(L,K)/f'rep{rep}_{initial}'
            if done(p):continue
            n=c['test_n'];ini=None
            if initial!='independent':
                ini=np.ones((n,L,L),np.int8)
                if initial=='mixed':ini[:n//2]*=-1
            te=simulate(c,p/'test',L,K,n,alltimes,[44,L,kk(K),rep,{'independent':0,'plus':1,'mixed':2}[initial]],ini);x,y=pooled(te,alltimes,times,L,c['lag']);length=min(max(c['coding_lengths']),len(x));order=balanced_order(len(te),len(times))[:length];x=x[order];y=y[order];save(p/'coding_order.npz',flat_indices=order,times=times);rows=[];local=out/'V4'/tag(L,K)/f'rep{rep}';ls=json.loads((local/'selection.json').read_text())
            for mode,path,s in [('source',src,sel),('local',local,ls)]:
                for name in dict.fromkeys([s['discovered'],'uniform_d1','persist_d1']):
                    model,_=C.read_header((path/'models'/(name+'.bin')).read_bytes());res=C.write_code(p/f'{mode}_{name}.emc',model,x,y,L*L,c['frequency_total']);rows.append(dict(L=L,K=K,rep=rep,initial=initial,mode=mode,model=name,n=length,**res))
            csv(p/'transfer.csv',rows);complete(p)
    # size transfer, dimension-independent library operations only; same normalized dynamics.
    for L,rep in itertools.product(c['coding_sizes'],range(c['learning_repeats'])):
        if L==min(c['coding_sizes']):continue
        L0=min(c['coding_sizes']);src=out/'V4'/tag(L0,.60)/f'rep{rep}';sel=json.loads((src/'selection.json').read_text());p=out/'V4_size_transfer'/tag(L,.60)/f'rep{rep}'
        if done(p):continue
        times=grid(L,c['coding_horizon']);alltimes=np.array(sorted(set(times)|set(times+c['lag'])));te=simulate(c,p/'test',L,.60,c['test_n'],alltimes,[45,L,600,rep]);x,y=pooled(te,alltimes,times,L,c['lag']);length=min(max(c['coding_lengths']),len(x));order=balanced_order(len(te),len(times))[:length];x=x[order];y=y[order];save(p/'coding_order.npz',flat_indices=order,times=times);rows=[]
        for name in dict.fromkeys(['uniform_d1',sel['discovered']]):
            if name.startswith('pca_'):continue
            model,_=C.read_header((src/'models'/(name+'.bin')).read_bytes());res=C.write_code(p/f'{name}.emc',model,x[:length],y[:length],L*L,c['frequency_total']);rows.append(dict(source_L=L0,target_L=L,K=.60,rep=rep,model=name,n=length,**res))
        local=out/'V4'/tag(L,.60)/f'rep{rep}';ls=json.loads((local/'selection.json').read_text());
        for name in dict.fromkeys(['uniform_d1',ls['discovered']]):
            model,_=C.read_header((local/'models'/(name+'.bin')).read_bytes());res=C.write_code(p/f'local_{name}.emc',model,x,y,L*L,c['frequency_total']);rows.append(dict(source_L=L,target_L=L,K=.60,rep=rep,model=name,n=length,**res))
        csv(p/'transfer.csv',rows);complete(p)

def aggregate(c,out):
    p=out/'summary';p.mkdir(exist_ok=True)
    for module,filename,label in [('V1','exact.csv','exact'),('V2','summary.csv','spatial'),('V3_V5','representation.csv','representation'),('V3_V5','timing.csv','timing'),('V3_V5','timing_bootstrap.csv','timing_bootstrap'),('V4','coding.csv','coding'),('V4_transfer','transfer.csv','transfer'),('V4_size_transfer','transfer.csv','size_transfer')]:
        files=sorted((out/module).rglob(filename)) if (out/module).exists() else [];files=[f for f in files if done(f.parent)]
        if files:csv(p/(label+'.csv'),pd.concat([pd.read_csv(f) for f in files],ignore_index=True))
    rr=[]
    for f in sorted((out/'V4').rglob('coding.csv')) if (out/'V4').exists() else []:
        if not done(f.parent):continue
        d=pd.read_csv(f);sel=json.loads((f.parent/'selection.json').read_text())['discovered']
        for n,a in d.groupby('n'):
            a=a.set_index('model');v=a.loc[sel];row=dict(L=v.L,K=v.K,rep=v.rep,n=n,selected=sel,selected_bits=v.actual_bits)
            for k in ['constant_d1','persist_d1','uniform_d1','micro_d1']:row['gain_vs_'+k]=a.loc[k,'actual_bits']-v.actual_bits
            rr.append(row)
    if rr:csv(p/'coding_gains.csv',rr)
    if (p/'timing_bootstrap.csv').exists():
        df=pd.read_csv(p/'timing_bootstrap.csv');rr=[]
        for (L,K,th),d in df.groupby(['L','K','threshold']):
            ok=d[['C_t','E_t','O_t']].notna().all(axis=1);good=ok&(d.C_t<d.E_t)&(d.E_t<d.O_t);rr.append(dict(L=L,K=K,threshold=th,n=len(d),complete=int(ok.sum()),ordered=int(good.sum()),p_complete=ok.mean(),p_order_all=good.mean(),p_order_complete=good.sum()/ok.sum() if ok.sum() else np.nan))
        csv(p/'crossing_frequencies.csv',rr)
        # descriptive size exponent on confirmed median crossings, >=5 sizes; sensitivity to sampled intervals.
        d=pd.read_csv(p/'timing.csv');rows=[]
        for (K,th),a in d.groupby(['K','threshold']):
            z=a[a.E_status=='confirmed'].groupby('L')[['E_t','E_lower']].median().dropna();z=z[z.E_t>0]
            if len(z)>=5:
                vals={}
                for label,v in [('upper',z.E_t),('lower',z.E_lower.clip(lower=1))]:vals['z_'+label]=np.polyfit(np.log(z.index),np.log(v),1)[0]
                rows.append(dict(K=K,threshold=th,n_sizes=len(z),**vals))
        csv(p/'size_exponent.csv',rows if rows else [dict(status='insufficient confirmed sizes')])
        rr=[]
        for (K,th,rep),a in d.groupby(['K','threshold','rep']):
            z=a[(a.E_status=='confirmed')&(a.E_t>0)].sort_values('L')
            if len(z)>=5:rr.append(dict(K=K,threshold=th,rep=rep,n_sizes=len(z),z_upper=np.polyfit(np.log(z.L),np.log(z.E_t),1)[0],z_lower=np.polyfit(np.log(z.L),np.log(z.E_lower.clip(lower=1)),1)[0]))
        csv(p/'size_exponent_repetitions.csv',rr if rr else [dict(status='insufficient confirmed sizes')])
        # one frozen time per cell/repetition; Holm across paired test contrasts
        rr=[]
        for f in sorted((out/'V3_V5').rglob('predictions.csv')):
            if not done(f.parent):continue
            a=pd.read_csv(f);L=int(a.L.iloc[0]);K=float(a.K.iloc[0]);rep=int(a.rep.iloc[0]);t=min(a.t.unique(),key=lambda v:abs(v-.16*L*L));a=a[a.t==t].pivot(index='replica',columns='model',values='mse')
            for base in ['mean','persist']:
                diff=a[base]-a['latent1'];stat=ttest_rel(a[base],a['latent1'],alternative='greater');rr.append(dict(L=L,K=K,rep=rep,t=t,baseline=base,gain=diff.mean(),p=float(stat.pvalue) if np.isfinite(stat.pvalue) else 1.0))
        if rr:
            df=pd.DataFrame(rr).sort_values('p');df['holm_p']=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()*np.arange(len(df),0,-1)));csv(p/'holm.csv',df)

def config_profile(base,profile):
    c=dict(base);c['profile']=profile
    if profile=='full':c.update(focused_sizes=[8,16,24,32,48,64,96,128],focused_horizon_cap=65536)
    if profile=='smoke':c.update(ring_sizes=[4,6,12],ring_horizon=30,couplings=[0,.44,.60,.75],dense_sizes=[8,16],focused_sizes=[8,16],focused_K=[.44,.60],physical_n=8,train_n=12,dev_n=8,test_n=8,learning_repeats=1,dense_horizon=16,focused_horizon_cap=16,physical_bootstrap=30,refit_bootstrap_per_cell=4,inner_bootstrap=20,training_budgets=[8,12],dimensions=[1,2],oracle_continuations=8,oracle_cases_per_cell=4,coding_sizes=[8,16],coding_K=[0,.44,.60],coding_horizon=16,coding_lengths=[8,16,32],chunk=4,exact_mi_max_n=6,exact_mi_times=[0,1,10,30],master_seed=2026121800)
    return c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile',choices=['smoke','core','full'],default='smoke');ap.add_argument('--config',default=str(ROOT/'config.json'));ap.add_argument('--out');ap.add_argument('--modules',default='V1,V2,V3,V4,V5');ap.add_argument('--aggregate-only',action='store_true');ap.add_argument('--plan',action='store_true');args=ap.parse_args();base=json.loads(Path(args.config).read_text());c=config_profile(base,args.profile);out=Path(args.out or ROOT/'results'/args.profile).resolve();mods=set(args.modules.upper().split(','));assert mods<={'V1','V2','V3','V4','V5'}
    assert c['master_seed']>=0 and c['physical_n']>=4 and c['train_n']>=max(c['dimensions'])+2 and c['dev_n']>=4 and c['test_n']>=4 and c['learning_repeats']>=1 and c['refit_bootstrap_per_cell']%c['learning_repeats']==0 and c['physical_bootstrap']>=20 and c['inner_bootstrap']>=20
    assert all(L%2==0 and L>=8 for L in c['dense_sizes']+c['focused_sizes']+c['coding_sizes']) and all(n%2==0 and 4<=n<=12 for n in c['ring_sizes']) and c['frequency_total']>max(c['coding_sizes'])**2+1
    if args.plan:
        print(json.dumps(c,indent=2));print('V1 cells',len(c['ring_sizes'])*len(c['couplings']));print('V3/V5 learning runs',len(c['focused_sizes'])*len(c['focused_K'])*c['learning_repeats']);print('V4 learning runs',len(c['coding_sizes'])*len(c['coding_K'])*c['learning_repeats']);return
    out.mkdir(parents=True,exist_ok=True);f=out/'frozen_config.json';codehash={k:hashfile(ROOT/k) for k in ['run_all.py','engine.py','codec.py']}
    if f.exists():
        assert json.loads(f.read_text())==c,'Frozen config mismatch: use a new output directory.';assert json.loads((out/'code_hashes.json').read_text())==codehash,'Code changed: do not resume old confirmation run.'
    else:dump(f,c);dump(out/'code_hashes.json',codehash)
    import scipy, numba, sklearn
    env=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),cpu_count=os.cpu_count(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,numba=numba.__version__,sklearn=sklearn.__version__)
    ef=out/'environment.json'
    if ef.exists():assert json.loads(ef.read_text())==env,'Environment changed: use separate output directory.'
    else:dump(ef,env)
    set_num_threads(min(c['threads'],nc.NUMBA_NUM_THREADS));start=time.perf_counter();startstamp=stamp();dump(out/'status.json',dict(status='running',started=startstamp,modules=sorted(mods)))
    try:
        with threadpool_limits(limits=min(c['threads'],4)):
            if not args.aggregate_only:
                if 'V1'in mods:V1(c,out)
                if 'V2'in mods:V2(c,out)
                if mods&{'V3','V5'}:V3V5(c,out)
                if 'V4'in mods:V4(c,out)
            aggregate(c,out)
        dump(out/'status.json',dict(status='requested_modules_completed',started=startstamp,finished=stamp(),elapsed_seconds=time.perf_counter()-start,modules=sorted(mods)))
    except BaseException as e:
        dump(out/'status.json',dict(status='interrupted_or_failed',started=startstamp,error=repr(e),finished=stamp()));raise
    finally:
        with (out/'run_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(json.loads((out/'status.json').read_text()))+'\n')
        files=[p for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.tmp')];dump(out/'manifest.json',dict(profile=c['profile'],files=[dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=hashfile(p)) for p in files],completed_cells=[str(p.parent.relative_to(out)) for p in out.rglob('DONE.json')]))
if __name__=='__main__':main()
