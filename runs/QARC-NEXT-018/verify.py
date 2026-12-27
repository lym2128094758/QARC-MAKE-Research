"""Independent global branching proof. Standard library for proof replay; --local for score obligations."""
import itertools,json,gzip,sys,hashlib,math
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
if not __debug__: raise RuntimeError('assertions required')
O=Path(__file__).resolve().parent/'evidence'
local='--local' in sys.argv
if local: import inputs as src
S=25*2**40
def read(f):return json.loads((O/(f+'.json')).read_bytes())
def rows(f):
    with gzip.open(O/(f+'.jsonl.gz'),'rb') as stream:yield from map(json.loads,stream)
def digest(records):return hashlib.sha256(json.dumps(sorted(records),separators=(',',':')).encode()).hexdigest()
def independent_bound(edges,inc,cuts,limit):
    # No decomposition. Branch over every relevant child. Close a branch only
    # when the number of distinct claims already disproved reaches the incumbent.
    freq=Counter(edges[e][1] for i,B in cuts for e in B)
    order=sorted(freq,key=lambda v:(-freq[v],v))
    end=defaultdict(list)
    for i,B in cuts:
        end[max(order.index(edges[e][1]) for e in B)].append((1<<i,sum(1<<e for e in B)))
    weights=[1]
    for v in reversed(order):weights.insert(0,weights[0]*len(inc[v]))
    def check(d,x,bad):
        if bad.bit_count()>=limit:return weights[d],1
        assert d<len(order),'strict improvement found'
        num=leaves=0
        for e in inc[order[d]]:
            y=x|(1<<e);miss=bad
            for bit,mask in end[d]:
                if not y&mask:miss|=bit
            n,m=check(d+1,y,miss);num+=n;leaves+=m
        return num,leaves
    count,leaves=check(0,0,0)
    assert count==weights[0]
    return len(order),count,leaves
@lru_cache(None)
def source(ds,m):
    ids,x,_=src.scores(ds,m)
    return {src.token(ds,i):s for i,s in zip(ids,x)}
def score(ds,m,u,sha=None):
    s=source(ds,m)[u]
    if sha:assert hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()==sha
    return s.tolist()
def feasible(s,q,t,arcs,single=False):
    # Least extension by reverse lower propagation; no call to generator.
    a=[max(0,x-t) for x in s];b=[min(S,x+t) for x in s]
    if not single:
        for v in q:a[v]=b[v]=s[v]
    for v in q:
        l=a.copy();l[v]=0
        for i,j in reversed(arcs):
            if l[j]-S//10>l[i]:l[i]=l[j]-S//10
        ok=all(x<=y or k==v for k,(x,y) in enumerate(zip(l,b)))
        if ok!=single:return ok
    return single
def verify(tag):
    p=read(tag);E=p['edges'];records=p['records'];n=len(records)
    assert p['S']==S and p['epsilon']==S//10 and digest(records)==p['event_sha']
    assert all(a['digest']==a['archive'] for a in p['audit'])
    inc=defaultdict(list);arcs=set()
    for e,(u,v) in enumerate(E):
        assert u!=v and (u,v) not in arcs and 0<=min(u,v)<=max(u,v)<len(p['axis'])
        inc[v].append(e);arcs.add((u,v))
    assert all(max(inc.get(u,[-1]))<e for e,(u,v) in enumerate(E))
    if local:
        axis,graph=src.graph(p['graph'])
        assert axis==p['axis'] and list(map(list,graph))==E
        model={a['cell']:a['model'] for a in p['audit']}
        data=[score(p['graph'],model[c],u,h) for c,u,q,t,h in records]
        for s,(_,_,q,t,_) in zip(data,records):
            assert feasible(s,q,t,E,True) and not feasible(s,q,t,E)
    batch=defaultdict(list)
    for r,i,v,B,z in rows(tag+'-cuts'):batch[r].append((i,v,B,z))
    constraints=[];best=n+1
    for r,row in enumerate(p['rounds']):
        X=set(row['selected']);miss=set(row['lost']);bad={i for i,B in constraints if X.isdisjoint(B)}
        assert row['step']==r and row['status']=='integer_exhaustive'
        assert len(X)==len(inc) and all(len(X.intersection(g))==1 for g in inc.values())
        assert row['y_zero']==sorted(bad) and bad<=miss and miss<=set(range(n))
        assert row['lower']==len(bad)==n-row['U']
        size,total,leaves=independent_bound(E,inc,constraints,len(bad))
        if local:
            arcs=[E[e] for e in sorted(X)]
            actual={i for i,(_,_,q,t,_) in enumerate(records) if feasible(data[i],q,t,arcs)}
            assert actual==miss
        best=min(best,len(miss))
        assert len(miss)==n-row['R'] and best==row['upper']>=len(bad)
        assert [b[0] for b in batch[r]]==sorted(miss-bad) and len(batch[r])==row['added']
        for i,v,B,z in batch[r]:
            _,_,q,t,_=records[i]
            assert v in q and len(z)==len(p['axis']) and all(type(x)==int and 0<=x<=S for x in z)
            assert B and X.isdisjoint(B) and B==[e for e,(a,b) in enumerate(E) if z[b]-z[a]>S//10]
            if local:
                assert all(k==v or abs(y-x)<=(0 if k in q else t) for k,(x,y) in enumerate(zip(data[i],z)))
            constraints.append((i,B))
        print(tag,r,'lower',len(bad),'upper',best,'variables',size,'assignments covered',total,'terminal branches',leaves)
    assert set(batch)==set(range(len(p['rounds']))) and len(constraints)==p['cut_count']
    assert best==len(bad)==p['exact_loss']==n-p['rounds'][p['winner']]['R']
@lru_cache(None)
def closure(ds):
    if local:axis,E=src.graph(ds)
    else:
        x=read(ds);axis=x['axis'];E=x['edges']
    # Reverse DAG dynamic programming, in contrast to the forward BFS.
    d=[{} for _ in axis]
    for u,v in reversed(E):
        for b,n in [(v,0),*d[v].items()]:d[u][b]=min(d[u].get(b,len(axis)),n+1)
    return {(i,j):k for i,row in enumerate(d) for j,k in row.items()},set(map(tuple,E))
def check_paths():
    doc=read('three')
    details={(r['cell'],r['key']):r for r in doc['details']}
    audits={r['cell']:r for r in doc['audit']}
    assert all(r['digest']==r['archive'] for r in audits.values())
    counted=Counter();seen=set();pair_count=0;events=Counter()
    for c,u,q,t,k,bad in rows('conflicts'):
        assert (c,u) not in seen;seen.add((c,u));events[c]+=1
        a=audits[c];ds=a['dataset']
        assert t==a['tau_grid'] and len(q)==len(set(q))==a['actual_k']
        if local or k==3:
            d,arcs=closure(ds)
            assert all(all(e in arcs for e in zip(p,p[1:])) and d[p[0],p[-1]]==len(p)-1 for p,m in bad)
        observed={(p[0],p[-1]):m for p,m in bad}
        assert len(observed)==len(bad) and all(m>0 for m in observed.values())
        if local:
            s=score(ds,a['model'],u,details[c,u]['score_sha'] if k==3 else None)
            expected={}
            for (i,j),h in d.items():
                delta=s[j]-s[i]-h*(S//10)
                assert (len(set(q)-{i,j})==0 or delta<=2*t)
                margin=delta-t*((i not in q)+(j not in q))
                if margin>0:expected[i,j]=margin
            assert observed==expected
        sets=[{p[0],p[-1]}&set(q) for p,m in bad]
        assert all(sets) and not set.intersection(*sets)
        if any(not (x&y) for x,y in itertools.combinations(sets,2)):assert k==2
        else:
            r=details.pop((c,u))
            assert k==3 and q==r['q'] and t==r['t'] and ds==r['graph'] and bad==r['conflicts']
            assert len(d)==r['reachable'] and r['sets']==[sorted(x) for x in sets]
            assert len(set(r['triple']))==3 and not set.intersection(*(sets[i] for i in r['triple']))
            assert r['pairs_checked']==math.comb(len(sets),2)
            pair_count+=r['pairs_checked']
        counted[k]+=1
    assert not details and all(events[c]==r['K'] for c,r in audits.items())
    print('certificate lengths',dict(counted),'triple pair comparisons',pair_count)
if __name__=='__main__':
    for tag in ['cell25','common','old601']:verify(tag)
    check_paths()
    print('PASS', 'including score boxes, forest replay and complete conflict search' if local else 'combinatorial obligations only; --local required for score-dependent claims')
