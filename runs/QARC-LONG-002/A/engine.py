"""Independent endpoint scan and reverse-edge oracle for four distinct displayed coordinates."""
import sys,os,math,time,gzip,json,base64,itertools,subprocess as sp,platform,hashlib
from pathlib import Path
from graphlib import TopologicalSorter
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np
import scipy
from scipy.special import expit
H=Path(__file__).resolve().parent
R=H.parents[2]
sys.path.insert(0,str(R/'runs/QARC-LONG-001'))
import datasets
from io_long import read,token,serial,atomic,abbreviated,digest,e,dump
from models import grid
if not __debug__:raise RuntimeError('Assertions required')
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))
plan=read(H/'PLAN.json')
S=25*2**40
E=S//10
taus=plan['parameters']['taus']
seeds=plan['seed_pool']
def arr(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def key(f,s,i):return hashlib.sha256(f'{f}|{s}|{i}'.encode()).digest()
def rng(f,s,i):return np.random.default_rng(int.from_bytes(key(f,s,i)[:8],'big'))
def folds(f,s,ids):
    order=sorted(range(len(ids)),key=lambda i:key(f,s,ids[i]))
    return np.argsort(order)%5,np.array(order)
def top(x,axis):
    order=np.argsort(np.argsort(axis))
    return np.lexsort((np.broadcast_to(order,x.shape),-x),axis=1)[:,:4].copy()
def graph(axis,links):
    pos={m:i for i,m in enumerate(axis)}
    parents={i:[] for i in range(len(axis))}
    for a,b in links:parents[pos[b]].append(pos[a])
    order=list(TopologicalSorter(parents).static_order())
    edges=[(a,b) for b in order for a in parents[b]]
    dist=[{} for _ in axis]
    for a,b in edges:
        ds=dist[b]
        ds[a]=1
        for i,w in dist[a].items():ds[i]=min(ds.get(i,len(axis)),w+1)
    i,j,w=np.array([(a,b,d) for b,m in enumerate(dist) for a,d in m.items()],np.int64).T
    return edges,i,j,w*E
def score(s,q,g):
    # Four-terminal D from tightest path. Determine one-edit feasibility
    # by intersecting every obstructing endpoint set with each candidate.
    edges,i,j,w=g
    assert q.shape==(len(s),4) and np.all(np.diff(np.sort(q),axis=1)>0)
    states=[]
    for b in range(0,len(s),256):
        x=s[b:b+256];a=q[b:b+256];r=np.arange(len(x))
        mark=np.zeros(x.shape,np.int8)
        mark[r[:,None],a]=np.array([1,2,4,8])
        m=mark[:,i]|mark[:,j]
        bg=2-(mark[:,i]>0).astype(np.int8)-(mark[:,j]>0).astype(np.int8)
        gap=x[:,j]-x[:,i]-w
        worst=gap.max(axis=1)
        vals=[]
        for tau in taus:
            t=S*tau//100
            d=worst<=2*t
            bad=gap>bg.astype(np.int64)*t
            # nonempty intersection iff some single release suffices
            common=np.bitwise_and.reduce(np.where(bad,m,15),axis=1)
            inf=(bad&(m==0)).any(axis=1)
            k=d&(common==0)
            assert not (d&inf).any()
            vals.append(np.column_stack((d,k,inf)))
        states.append(vals)
    return np.concatenate(states,axis=1)
def oracle(s,q,edges,states,sample_order):
    # Original arcs only: reverse lower-envelope extension, independently try
    # every single query, every one-edit release and full release.
    d,k,inf=states.T
    test=np.r_[np.flatnonzero(k),sample_order[~k[sample_order]][:100]]
    x=s[test].T.copy();a=q[test].T.copy();r=np.arange(len(test))
    t=S//5
    def admissible(mode,c=None):
        lo=np.maximum(x-t,0);hi=np.minimum(x+t,S)
        if mode=='edit':lo[a,r]=hi[a,r]=x[a,r]
        u=a if c is None else c
        lo[u,r]=0;hi[u,r]=S
        for i,j in reversed(edges):lo[i]=np.maximum(lo[i],lo[j]-E)
        return (lo<=hi).all(axis=0)
    ok=np.logical_and.reduce([admissible('single',v) for v in a])
    one=np.logical_or.reduce([admissible('edit',v) for v in a])
    full=admissible('all')
    v=np.column_stack((ok,ok&~one,~full))
    assert np.array_equal(v,states[test]),('oracle discrepancy',test[(v!=states[test]).any(1)].tolist())
    return len(test),arr(test)
def packed(v):return base64.b64encode(np.packbits(v,bitorder='little').tobytes()).decode()
def unpacked(b,n):return np.unpackbits(np.frombuffer(base64.b64decode(b),dtype=np.uint8),bitorder='little',count=n).astype(bool)
def load(ds,m):
    ids,axis,links,data,fixed,meta=(datasets.oi(A,m) if ds=='OI' else datasets.coco(A,m) if ds=='COCO' else datasets.audio(A))
    if ds=='FSD':
        meta['uploaders']=[r['uploader'] for r in read(e(R,'010')/'audio-groups.json')['fit']]
        ev_up=[r['uploader'] for r in read(e(R,'010')/'audio-groups.json')['eval']]
        assert not set(meta['uploaders'])&set(ev_up) and len(set(ev_up))==len(ids)
        assert not set(meta['fit_ids'])&set(meta['groups'])
    else:assert not set(ids)&set(meta['fit_ids'])
    assert len(set(ids))==len(ids) and len(set(meta['fit_ids']))==len(meta['fit_ids'])
    x=data['cos' if ds=='COCO' else 'logits']; fit=data['fit']
    assert np.isfinite(x).all() and np.isfinite(fit).all()
    if ds=='FSD':fixed=None
    return ids,axis,links,x,fit,fixed,meta
def fit_scores(x,fit,meta,ids,f,s):
    params=[];errors=[]
    def mapped(a,b):
        mu=a.mean();sd=a.std()
        assert sd>0
        params.append([len(a),float(mu),float(sd)])
        long=a.T.copy()
        err=max(abs(float(long.mean())-mu),abs(float(long.std())-sd))
        errors.append(float(err))
        return expit((b-mu)/sd)
    if f=='independent':raw=mapped(fit,x);ix=np.arange(len(fit))
    elif f=='crossfit5':
        ix,_=folds(f,s,ids);raw=np.empty_like(x);done=np.zeros(len(x),int)
        for j in range(5):
            tr=ix!=j;te=ix==j
            assert not (tr&te).any() and tr.sum()==2400
            raw[te]=mapped(x[tr],x[te]);done[te]+=1
        assert (done==1).all()
    elif f=='ensemble':
        ix,_=folds(f,s,meta['fit_ids']);raw=np.zeros_like(x)
        for j in range(5):
            tr=ix!=j
            assert tr.sum()==len(ix)*4//5
            raw+=mapped(fit[tr],x)
        raw/=5
    elif f=='subset':
        _,order=folds(f,s,meta['fit_ids']);ix=order[:len(order)*4//5]
        assert len(set(ix))==len(ix)
        raw=mapped(fit[ix],x)
    elif f=='upload':
        up=meta['uploaders'];unique=sorted(set(up))
        draws=rng(f,s,'FSD').choice(unique,len(unique),replace=True)
        ix=np.array([i for u in draws for i,k in enumerate(up) if k==u]);raw=mapped(fit[ix],x)
    else:raise KeyError(f)
    assert raw.shape==x.shape and np.isfinite(raw).all()
    return grid(raw),dict(params=params,fold_or_draw=arr(ix.astype('<i8')),max_moment_delta=max(errors))
