"""All-path DNF -> recordwise safe dominance and max-agreement exact cover.
No prior forest assignment, local tables or cuts feed the optimizer.
"""
import os,itertools,json,hashlib,sys,time,math,gzip,statistics
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from collections import defaultdict,Counter
import numpy as np
from scipy.special import expit,softmax
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'QARC-NEXT-018'))
import inputs as I
if not __debug__:raise RuntimeError('assertions required')
C=H.parent/'QARC-LONG-002/C'
S=I.S;eps=I.EPS
def save(f,x):
    tmp=f.with_suffix('.part')
    tmp.write_bytes(I.pack(x)+b'\n');tmp.replace(f)
def load(ds):
    if ds=='wordnet':
        E=I.read(C/'graph.json')['edges'];D=I.read(C/'audit.json')['results']
        rows=defaultdict(list);out=[]
        for c,key,q,d,k in I.lines(C/'samples.jsonl.gz'):
            rows[c].append((key,q,d,k))
        for a in D:
            c=a['cell'];m=a['model']
            p=I.A/'QARC-LONG-002/C'/(m+'.npy')
            assert I.sha(p)==I.read(C/(m+'.json'))['score_file_sha']
            s=np.load(p)
            if a['mode']=='fit':s=expit((s-a['mu'])/a['sd'])
            elif m!='centroid':s=softmax(s,axis=1)
            s=np.rint(s*2**40).astype('int64')*25
            assert hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()==a['score_sha']
            for j,(key,q,d,k) in enumerate(rows[c]):
                if k:
                    assert d and q==np.argsort(-s[250+j],kind='stable')[:4].tolist()
                    out.append((c,key,q,round(S*a['tau']),s[j+250]))
        return E,out
    doc=I.read(I.ev('018')/(ds+'.json'))
    E=doc['edges'];assert [list(e) for e in I.graph(ds)[1]]==E
    inputs={}
    for a in doc['audit']:
        m=a['model']
        if m not in inputs:
            ids,x,_=I.scores(ds,m)
            inputs[m]={I.token(ds,k):v for k,v in zip(ids,x)}
    which={a['cell']:a['model'] for a in doc['audit']}
    out=[]
    for c,key,q,t,h in doc['records']:
        s=inputs[which[c]][key]
        assert hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()==h
        out.append((c,key,q,t,s))
    return E,out
def compare_raw(E,events):
    lost=set()
    by=defaultdict(list)
    for i,(_,_,q,t,s) in enumerate(events):by[len(q),t].append(i)
    for (k,t),idx in by.items():
        for first in range(0,len(idx),256):
            g=idx[first:first+256];x=np.stack([events[i][4] for i in g]);Q=np.array([events[i][2] for i in g]);ix=np.arange(len(g))
            for v in Q.T:
                a=np.maximum(0,x-t);b=np.minimum(S,x+t)
                a[ix[:,None],Q]=b[ix[:,None],Q]=x[ix[:,None],Q]
                a[ix,v]=0;b[ix,v]=S
                for i,j in reversed(E):a[:,i]=np.maximum(a[:,i],a[:,j]-eps)
                lost.update(g[j] for j in np.flatnonzero((a<=b).all(1)))
    return sorted(lost)
def pathbook(E,n):
    paths=[[] for _ in range(n)]
    for a,b in E:
        paths[b].append((a,b));paths[b].extend(p+(b,) for p in paths[a])
    return list(itertools.chain.from_iterable(paths))
def minimal(cubes):
    out=[]
    for s in sorted(set(cubes),key=lambda x:(len(x),sorted(x))):
        if not any(a<=s for a in out):out.append(s)
    return out
def factor(q,bad,needs,ends,domains):
    # Single edit e fails iff at least one surviving blocker excludes e. Distribute AND over OR.
    cubes=[frozenset()]
    for v in q:
        options=minimal(needs[j] for j in bad if v not in ends[j])
        cubes=minimal(s|o for s in cubes for o in options if len(dict(s|o))==len(s|o))
    scope=sorted({b for s in cubes for b,a in s})
    allowed=[]
    for values in itertools.product(*(domains[v] for v in scope)):
        choice=set(zip(scope,values))
        if any(s<=choice for s in cubes):allowed.append(values)
        # Independently evaluate all surviving bad endpoint intersections on this assignment.
        # A dominated support can omit variables, so test on the original support separately below.
    return cubes,scope,allowed
def factors(E,events,D):
    n=len(events[0][4]);paths=pathbook(E,n)
    left=np.array([a[0] for a in paths]);right=np.array([a[-1] for a in paths])
    ends=list(zip(left.tolist(),right.tolist()));lens=np.array([len(p)-1 for p in paths],dtype=np.int64)
    needs=[frozenset((b,a) for a,b in zip(p,p[1:]) if b in D) for p in paths]
    tables=[];result=[];checks=0
    for i,(c,u,q,t,x) in enumerate(events):
        budget=np.full(n,t,np.int64);budget[q]=0
        gap=x[right]-x[left]-lens*eps
        bad=np.flatnonzero(gap>budget[left]+budget[right]).tolist()
        assert bad and all(set(q)&set(ends[j]) for j in bad)
        for v in q:assert not any(gap[j]>2*t and v not in ends[j] for j in bad)
        cubes,scope,allowed=factor(q,bad,needs,ends,D)
        active=sorted({v for j in bad for v,a in needs[j]})
        for z in itertools.product(*(D[v] for v in active)):
            sel=set(zip(active,z));live=[set(q)&set(ends[j]) for j in bad if needs[j]<=sel]
            assert bool(live and not set.intersection(*live))==any(s<=sel for s in cubes)
            checks+=1
        rows=[list(r) for r in allowed]
        result.append([c,u,q,[[list(ends[j]),sorted(needs[j])] for j in bad],[sorted(z) for z in cubes],scope,rows])
        if len(allowed)==math.prod(len(D[v]) for v in scope):tables.append(((),[()]))
        else:tables.append((tuple(scope),allowed))
    return tables,result,checks,len(paths)
def eval_loss(tab,chosen):
    return [i for i,(scope,rows) in enumerate(tab) if tuple(chosen[v] for v in scope) not in rows]
def optimize(orig,D,dominance=True):
    # Delete dominated values one by one, carrying an auditable context-wise dominance witness.
    dom={v:list(a) for v,a in D.items()}
    steps=[];cells=0
    if dominance:
        changed=True
        while changed:
            changed=False
            for v in sorted(dom):
                if len(dom[v])==1:continue
                by=[(s,r) for s,r in orig if v in s]
                for a in dom[v].copy():
                    for b in dom[v]:
                        if b==a:continue
                        ok=True
                        for s,rows in by:
                            j=s.index(v)
                            for r in rows:
                                cells+=1
                                if r[j]==a and all(x in dom[t] for t,x in zip(s,r)) and r[:j]+(b,)+r[j+1:] not in rows:
                                    ok=False;break
                            if not ok:break
                        if ok:
                            dom[v].remove(a);steps.append((v,a,b));changed=True;break
    sol={v:d[0] for v,d in dom.items()};groups=[];base=0
    for i,(scope,rows) in enumerate(orig):
        if not scope:base+=not rows;continue
        active={v for v in scope if len(dom[v])>1}
        if not active:base+=tuple(sol[v] for v in scope) not in rows;continue
        idx=[i]
        for g in groups.copy():
            if active & g[0]:
                active.update(g[0]);idx.extend(g[1]);groups.remove(g)
        groups.append((active,idx))
    blocks=[]
    for group,ix in groups:
        nodes=sorted(group);count=math.prod(len(dom[t]) for t in nodes)
        def value(choice):
            sol.update(zip(nodes,choice))
            return sum(tuple(sol[t] for t in orig[j][0]) not in orig[j][1] for j in ix)
        best,x=min((value(c),c) for c in itertools.product(*(dom[v] for v in nodes)))
        sol.update(zip(nodes,x));base+=best
        blocks.append(dict(scope=nodes,records=sorted(ix),assignments=count,minimum=best))
    lost=eval_loss(orig,sol);assert len(lost)==base
    return dict(loss=base,choices=sol,lost=lost,dominance=steps,blocks=blocks,contexts=cells,assignments=sum(r['assignments'] for r in blocks))
def run(ds):
    started=time.perf_counter()
    E,events=load(ds);inc=defaultdict(list)
    for a,b in E:inc[b].append(a)
    D={b:sorted(a) for b,a in inc.items() if len(a)>1}
    assert not compare_raw(E,events)
    f,rows,checks,paths=factors(E,events,D)
    pre=time.perf_counter()-started
    times=[[],[]];opts=[None,None]
    for i in range(10):
        for flag in [i%2,1-i%2]:
            start=time.perf_counter_ns()
            opts[flag]=optimize(f,D,bool(flag));times[flag].append(time.perf_counter_ns()-start)
    assert opts[0]['loss']==opts[1]['loss']
    for result in opts:
        choice=result['choices']
        forest=[(a,b) for a,b in E if choice.get(b,a)==a]
        assert len(forest)==len(inc)
        assert compare_raw(forest,events)==result['lost']
    fixed=[i for i,(scope,vals) in enumerate(f) if len(vals)==0]
    # A direct incompatibility packing, independently of the master.
    unsat=[];by=defaultdict(list)
    for i,(scope,vals) in enumerate(f):
        for j,v in enumerate(scope):by[v].append((i,sorted({row[j] for row in vals})))
    for v,records in by.items():
        for (i,a),(j,b) in itertools.combinations(records,2):
            if a and b and not set(a)&set(b):unsat.append((v,i,a,j,b))
    used=set(fixed);packing=[]
    for v,i,a,j,b in sorted(unsat):
        if i not in used and j not in used:packing.append([v,i,a,j,b]);used.update((i,j))
    assert len(packing)+len(fixed)<=opts[0]['loss']
    proof=H/(ds+'-supports.jsonl.gz')
    with proof.open('wb') as fh,gzip.GzipFile(fileobj=fh,filename='',mode='wb',mtime=0) as z:
        for r in rows:z.write(I.pack(r)+b'\n')
    out=dict(dataset=ds,all_paths=paths,events=len(events),domains=D,support_sha=I.sha(proof),code=I.sha(Path(__file__)),
        graph_sha=hashlib.sha256(I.pack(E)).hexdigest(),input_sha=hashlib.sha256(b''.join(s.astype('<i8').tobytes() for *_,s in events)).hexdigest(),
        local_checks=checks,unconditional=sum(s==() and bool(a) for s,a in f),individual_loss=fixed,packing=packing,
        impossible_pairs=len(unsat),before=opts[0],after=opts[1],times_ns=times,prepare_s=pre,total_s=time.perf_counter()-started)
    save(H/(ds+'-forest.json'),out)
    print(ds,len(events),'records, loss',opts[1]['loss'],'packing',len(packing),'runs',[(r['assignments'],len(r['dominance'])) for r in opts],'median_ns',list(map(statistics.median,times)),flush=True)
if __name__=='__main__':
    for ds in ('common','old601','wordnet'):run(ds)
