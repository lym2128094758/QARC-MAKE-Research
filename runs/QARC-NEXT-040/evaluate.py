"""Deterministic real-cohort repair costs. Python 3.12 -I, one BLAS worker."""
import os,sys,time,json,itertools,platform,csv,hashlib,datetime
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path,maximum_bipartite_matching
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'QARC-NEXT-018'))
import inputs as I
if not __debug__:raise RuntimeError('assertions required')
S=I.S
EPS=I.EPS
P=I.read(H/'PLAN.json')
def sha(f):return I.sha(f)
def put(f,x):
    a=f.with_suffix('.part')
    a.write_bytes((json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
    a.replace(f)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def data(ds,m):
    axis,E=I.graph(ds)
    if (ds,m)==('old601','vit'):
        with np.load(I.local('public-rebuild-v1/predictions/vit-full/scores.npz'),allow_pickle=False) as f:
            assert f['mids'].tolist()==axis
            ids=f['ids'].tolist()
            x=np.rint(f['scores'].astype(float)*2**40).astype(np.int64)*25
    else:ids,x,_=I.scores(ds,m)
    assert len(ids)==len(set(ids))==P['samples'][ds] and x.shape==(len(ids),len(axis)) and np.all((x>=0)&(x<=S))
    return ids,x,np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),x.shape),-x),axis=1)[:,:32].copy()
def diag(axis,E):
    n=len(axis);inc=Counter(v for u,v in E);dep=np.zeros(n,int)
    for u,v in E:dep[v]=max(dep[v],1+dep[u])
    assert all(dep[v]>dep[u] for u,v in E)
    a,b=map(np.array,zip(*E))
    D=shortest_path(csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n)),method='D',directed=True,unweighted=True)
    p,c=np.where(np.isfinite(D)&(D>0))
    return dep,np.array([int(inc[i]>1) for i in range(n)]),np.bincount(a,minlength=n)>0,p,c,D[p,c].astype('int64')*EPS
def solve(edges,w):
    """Exact minimum weighted cover, branch on a vertex vs all its neighbors."""
    if not edges:return 0
    @lru_cache(None)
    def f(es):
        if not es:return 0,0
        adj={}
        for a,b in es:
            adj[a]=adj.get(a,0)|(1<<b)
            adj[b]=adj.get(b,0)|(1<<a)
        x=max(adj,key=lambda v:adj[v].bit_count())
        if adj[x].bit_count()==1:
            m=[min(e,key=lambda i:(w[i],i)) for e in es]
            return sum(w[i] for i in m),sum(1<<i for i in m)
        ns=adj[x]
        a,b=f(tuple(e for e in es if x not in e))
        c,d=f(tuple((u,v) for u,v in es if not (((1<<u)|(1<<v))&ns)))
        return min((a+w[x],b|(1<<x)),(c+sum(w[i] for i in adj if (1<<i)&ns),d|ns))
    return f(tuple(edges))[1]
def match(edges,w):
    """Independent certificate objective via unit clones and bipartite matching."""
    if not edges:return 0
    off=[0,*itertools.accumulate(w)]
    src=[];dst=[]
    for u,v in edges:
        for a in range(off[u],off[u+1]):
            for b in range(off[v],off[v+1]):src.append(a);dst.append(b)
    b=csr_matrix((np.ones(len(src)),(src,dst)),shape=(off[-1],off[-1]))
    return int((maximum_bipartite_matching(b,perm_type='column')!=-1).sum())
def greedy(es,ss,mid,w=None,force=0):
    # edges ordered by descending gap and THEN oriented MID tuple; no coalescing of different pairs
    state=force;chosen=[]
    while True:
        deg={};first=None
        for mask,e in es:
            if mask&state:continue
            if first is None:first=e
            for v in e:deg[v]=deg.get(v,0)+1
        if first is None:break
        if len(first)==1:i=first[0]
        else:
            a,b=first
            da,db=(deg[a],deg[b]) if w is None else (deg[a]*w[b],deg[b]*w[a])
            i=a if (-da,ss[a],mid[a])<(-db,ss[b],mid[b]) else b
        state|=1<<i;chosen.append(i)
    if w is not None:
        for i in reversed(chosen):
            if all(mask&(state^(1<<i)) for mask,e in es):state^=1<<i
    return state
def ordered(f,pair,mid):
    edges=list(pair.items())+[((i,),g) for i,g in f.items()]
    return [(sum(1<<i for i in e),e) for e,g in sorted(edges,key=lambda item:(-item[1],tuple(mid[i] for i in item[0])))]
def weights(q,branch):
    k=len(q)
    return [[1]*k,[1+int(i<(k+1)//2) for i in range(k)],[1+2*int(branch[v]) for v in q]]
def cost(mask,w):return sum(w[i] for i in range(len(w)) if (1<<i)&mask)
def witness(x,q,t,E,masks):
    # Actual maximum extension, independently checked on every graph edge (including redundant releases).
    n,k=q.shape;rx=np.arange(n)[:,None];cols=np.array([1<<j for j in range(k)],np.int64)
    masks=masks.astype(np.int64);free=(masks[:,None]&cols)!=0
    low=np.maximum(x-t,0);z=np.minimum(x+t,S)
    low[rx,q]=np.where(free,0,x[rx,q]);z[rx,q]=np.where(free,S,x[rx,q])
    for a,b in E:np.minimum(z[:,b],z[:,a]+EPS,out=z[:,b])
    ok=(z>=low).all(1)
    assert np.all(z>=0) and np.all(z<=S)
    src,dst=map(np.asarray,zip(*E));assert np.all(z[:,dst]-z[:,src]<=EPS)
    a=((x[rx,q]!=z[rx,q])*cols).sum(axis=1)
    assert not np.any(ok&((a&masks)!=a))
    return ok,a
def check_batch(x,q,t,E,A):
    # Evaluate only distinct nonempty masks per row and infer duplicates by exact identity.
    n,k=q.shape;outputs=np.zeros(A.shape,np.uint32)
    seen={}
    for b in range(0,n,192):
        rs=slice(b,b+192);a=A[rs].astype(np.int64)
        ids=np.repeat(np.arange(len(a)),a.shape[1])
        codes=(ids<<32)|a.ravel()
        distinct,ix=np.unique(codes,return_inverse=True)
        row=distinct>>32;masks=distinct&0xffffffff
        ok,z=witness(x[b+row],q[b+row],t,E,masks)
        assert ok.all()
        outputs[rs]=z[ix.reshape(-1)].reshape(a.shape)
    return outputs
def run(ds,m):
    begin=stamp();tm=time.perf_counter()
    axis,E=I.graph(ds);dep,multi,branch,par,ch,dist=diag(axis,E)
    ids,x,ranks=data(ds,m)
    refs,_,base=data(ds,'vit'); refidx={i:j for j,i in enumerate(refs)}
    fixed=base[[refidx[i] for i in ids]];n=len(x)
    keys=np.array([I.token(ds,i) for i in ids],dtype='S20')
    binding=dict(plan=sha(H/'PLAN.json'),implementation=sha(Path(__file__)),loader=sha(Path(I.__file__)),
                 axis=hashlib.sha256(I.pack([axis,E])).hexdigest(),scores=digest(x.astype('<i8')),q=digest(ranks.astype('<i8')),keys=digest(keys),fixed=digest(fixed.astype('<i8')))
    f=H/(ds+'-'+m+'.npz');receipt=f.with_suffix('.json')
    if receipt.exists() and f.exists():
        rec=I.read(receipt)
        if rec['input']==binding and rec['sha256']==sha(f):
            print('RESUME',ds,m,flush=True);return
        raise ValueError('stale inputs or changed code '+str(f))
    times=Counter();counts=Counter();out=dict(keys=keys,q=ranks.astype(np.int16))
    dims=(len(P['k']),len(P['tau']),n)
    for k in ('pairs','forced','conflicts','residual','overlap','qdepth','qmulti','feasible'):out[k]=np.zeros(dims,np.uint16)
    out['release']=np.zeros(dims+(7,),np.uint32) # baseline, exact[3], reduced greedies[3]
    out['actual']=np.zeros_like(out['release'])
    out['cost']=np.zeros(dims+(3,4),np.int16) # opt, greedy changed, greedy released, reduced changed
    out['cost'].fill(-1)
    names=list(P['costs'])
    for ik,k in enumerate(P['k']):
        q=ranks[:,:k]
        overlap=np.array([len(set(a)&set(b)) for a,b in zip(q,fixed[:,:k])])
        for it,t in enumerate(I.T):
            c=ik,it
            out['overlap'][c]=overlap;out['qdepth'][c]=dep[q].max(axis=1);out['qmulti'][c]=multi[q].sum(axis=1)
            start=time.perf_counter();feasible=out['feasible'][c]
            qmap=np.full(x.shape,-1,dtype=np.int16)
            qmap[np.arange(n)[:,None],q]=np.arange(k)
            for lo in range(0,n,256):
                g=slice(lo,lo+256);u=qmap[g][:,par];v=qmap[g][:,ch]
                margin=x[g][:,ch]-x[g][:,par]-dist-t*((u<0).astype(np.int64)+(v<0))
                rows,cols=np.where(margin>0)
                groups=[[] for _ in range(len(u))]
                for a,b in zip(rows,cols):groups[a].append((int(u[a,b]),int(v[a,b]),int(margin[a,b])))
                for a,violations in enumerate(groups):
                    j=lo+a;index=c+(j,)
                    out['conflicts'][index]=len(violations)
                    if any(i<0 and z<0 for i,z,_ in violations):continue
                    feasible[j]=1
                    if not violations:continue
                    fgap={};pairs={}
                    for i,z,gap in violations:
                        if i>=0 and z>=0:pairs[i,z]=gap
                        else:
                            b=max(i,z);fgap[b]=max(fgap.get(b,0),gap)
                    force=sum(1<<i for i in fgap)
                    es=[(i,z) for i,z in pairs if i not in fgap and z not in fgap]
                    out['forced'][index]=len(fgap);out['pairs'][index]=len(pairs);out['residual'][index]=len(es)
                    nodes=q[j].tolist();mid=[axis[i] for i in nodes];ss=x[j,nodes].tolist()
                    wts=weights(nodes,branch);clauses=ordered(fgap,pairs,mid)
                    t0=time.perf_counter_ns()
                    old=greedy(clauses,ss,mid)
                    times['baseline_ns']+=time.perf_counter_ns()-t0
                    out['release'][index+(0,)]=old
                    for b,w in enumerate(wts):
                        t0=time.perf_counter_ns()
                        opt=force|solve(es,w)
                        times[names[b]+'_exact_ns']+=time.perf_counter_ns()-t0
                        t0=time.perf_counter_ns()
                        adv=greedy(clauses,ss,mid,w,force)
                        times[names[b]+'_reduced_ns']+=time.perf_counter_ns()-t0
                        t0=time.perf_counter_ns()
                        bound=cost(force,w)+match(es,w)
                        times[names[b]+'_match_ns']+=time.perf_counter_ns()-t0
                        assert all(edge&opt and edge&adv and edge&old for edge,_ in clauses)
                        assert bound==cost(opt,w)<=cost(adv,w)
                        out['release'][index+(b+1,)]=opt;out['release'][index+(b+4,)]=adv
                    counts['nonzero']+=1;counts['nonempty_residual']+=bool(es)
            times['total_enumeration_s']+=time.perf_counter()-start
            start=time.perf_counter()
            # Every impossible row must fail even when all displayed points are free.
            assert np.array_equal(witness(x,q,t,E,np.full(n,(1<<k)-1,np.int64))[0],feasible)
            keep=np.flatnonzero(feasible)
            actual=check_batch(x[keep],q[keep],t,E,out['release'][c][keep])
            assert np.array_equal(actual[:,1:],out['release'][c][keep,1:])
            out['actual'][c][keep]=actual
            wmat=np.stack([np.ones_like(q),np.broadcast_to(1+(np.arange(k)<(k+1)//2).astype(int),q.shape),1+2*branch[q]],axis=1)
            bits=(1<<np.arange(k,dtype=np.int64))
            for a in range(3):
                selections=(actual[:,a+1],actual[:,0],out['release'][c][keep,0],actual[:,a+4])
                for b,ms in enumerate(selections):
                    out['cost'][c][keep,a,b]=((((ms[:,None]&bits)>0)*wmat[keep,a]).sum(1))
            costarr=out['cost'][c][keep]
            assert np.all(costarr[:,:,0:1]<=costarr[:,:,1:])
            times['witness_s']+=time.perf_counter()-start
        print(ds,m,'k',k,'elapsed',round(time.perf_counter()-tm,2),flush=True)
    with f.with_suffix('.part').open('wb') as fh:np.savez_compressed(fh,**out)
    f.with_suffix('.part').replace(f)
    put(receipt,dict(axis=ds,model=m,N=n,edges=len(E),vertices=len(axis),depth=int(dep.max()),multi=int(multi.sum()),input=binding,sha256=sha(f),
        elapsed=time.perf_counter()-tm,started=begin,ended=stamp(),timing=times,counts=counts,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
if __name__=='__main__':
    for ds,models in P['datasets'].items():
        for m in models:
            if len(sys.argv)==1 or ds+'-'+m in sys.argv:run(ds,m)
