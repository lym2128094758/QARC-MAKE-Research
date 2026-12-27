"""No training imports. Pointwise recheck all single releases and all M5 actions on every Singapore alert."""
from pathlib import Path
import json,itertools,gzip,sys,collections,hashlib
H=Path(__file__).resolve().parent
S=25*2**40
if not __debug__:raise RuntimeError('assertions required')
def feasible(z,edges,Q,E,t):
    def hi(i):
        if i in E:return S
        return z[i] if i in Q else min(S,z[i]+t)
    def lo(i):
        if i in E:return 0
        return z[i] if i in Q else max(0,z[i]-t)
    return all(lo(j)-hi(i)<=S//10 for i,j in edges)
res=[];counts=[];mix=collections.Counter()
plan=json.loads((H/'singapore.json').read_bytes())
f=H/'singapore.json.gz'
assert hashlib.sha256(f.read_bytes()).hexdigest()==plan['scores']
for row in json.load(gzip.open(f)):
    a=row['axis'];fold=row['fold']
    edge=[(a.index(c.split('-')[0]),j) for j,c in enumerate(a) if '-' in c]
    assert not set(x for x,y in edge)&set(y for x,y in edge)
    for tau in [15,20,30]:
        t=S*tau//100
        target=next(u for u in plan['per_fold'] if u['tau']==tau/100 and u['fold']==fold)
        d=k=0;events=[]
        for idx,z in enumerate(row['scores']):
            Q=sorted(range(len(a)),key=lambda i:(-z[i],a[i]))[:4]
            if not all(feasible(z,edge,[i],[i],t) for i in Q):continue
            d+=1
            if any(feasible(z,edge,Q,[i],t) for i in Q):continue
            k+=1;events.append(idx)
            blockers=[[a[i],a[j]] for i,j in edge if not feasible(z,[(i,j)],Q,[],t)]
            costs={}
            for m in range(16):
                retained=[j for l,j in enumerate(Q) if not (m>>l)&1]
                costs[m]=next(n for n in range(len(retained)+1) if any(feasible(z,edge,retained,e,t) for e in itertools.combinations(retained,n)))
            r=min(m.bit_count() for m,c in costs.items() if c<=1)
            sets=[m for m,c in costs.items() if c<=1 and m.bit_count()==r]
            mix[tau,costs[0],r,len(sets)]+=1
            res.append(dict(tau=tau,fold=fold,idx=idx,q=[a[j] for j in Q],gaps=blockers,cost=costs[0],withdraw=r,optimal_masks=sets))
        assert d==target['D'] and k==target['K'] and events==target['events']
out=dict(cases=res,distinct_recordings=len({(r['fold'],r['idx']) for r in res}),conditions=len(res))
p=H/'casecheck.json'
if '--check' in sys.argv:assert json.loads(p.read_bytes())==out
else:p.write_bytes((json.dumps(out,indent=1)+'\n').encode())
print('PASS',len(res),out['distinct_recordings'],mix)
print('branch appearances',collections.Counter((r['tau'],i) for r in res for i,j in r['gaps']))
