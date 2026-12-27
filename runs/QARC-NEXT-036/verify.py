"""Read-only verification of identity, per-event release masks and report counts."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.special import expit
folder=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Do not disable assertions')
receipt=json.loads((folder/'receipt.json').read_bytes())
for f,h in receipt['files'].items():
    assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h,f
info=json.loads((folder/'axis.json').read_bytes());mids=info['mids'];names=info['names']
units=info['eval_keys']
a=np.load(folder/'records.npz');raw=np.load(folder/'logits.npz')
checked=0
for row in csv.DictReader((folder/'conditions.csv').open()):
    suffix=[.15,.2,.3].index(float(row['tau']))
    d,k,cmp,nr=a['-'.join([row['model'],row['map'],row['query'],str(suffix)])].astype(bool).T
    use={'all':np.ones(219,bool),'no_rain':nr,'no_rain_comparable':cmp&nr}[row['group']]
    assert tuple(map(int,(row['N'],row['D'],row['K'])))==(use.sum(),d[use].sum(),k[use].sum())
    checked+=1
audit=json.loads((folder/'top4_audit.json').read_bytes())
seen=set();outside=set()
for item in audit['records']:
    model=item['model'];method=item['mapping'];u=item['uid'];t=item['tau']
    X=raw[model].astype(float);z=X[100+units.index(u)]
    s=expit(z if method=='native' else (z-X[:100].mean())/X[:100].std())
    assert np.allclose(s,item['before_36'],atol=5e-13,rtol=0)
    q=np.argsort(-s,kind='stable')[:4]
    assert [names[j] for j in q]==item['query']
    # Independent feasibility: propagate all ancestor upper envelopes synchronously.
    feasible=[]
    for mask in range(16):
        lower=np.maximum(0,s-t);upper=np.minimum(1,s+t)
        for j,c in enumerate(q):
            lower[c],upper[c]=(0,1) if mask&(1<<j) else (s[c],s[c])
        for _ in range(36):
            nxt=upper.copy()
            for a1,b1 in info['edges']:
                x=mids.index(a1);y=mids.index(b1);nxt[y]=min(nxt[y],upper[x]+.1)
            if np.array_equal(nxt,upper):break
            upper=nxt
        if np.all(upper>=lower-1e-12):feasible.append(mask)
    m=min(b.bit_count() for b in feasible)
    assert m==item['min_edits']==2
    opts=sorted(tuple(names[c] for j,c in enumerate(q) if (b>>j)&1) for b in feasible if b.bit_count()==m)
    assert opts==sorted(tuple(e['edited']) for e in item['solutions'])
    seen.add((model,method,t,u))
    if item['no_rain']:outside.add(u)
expected={(model,method,t,uid) for model in ('AST','PANNs') for method in ('fit','native') for j,t in enumerate((.15,.2,.3))
      for uid,h in zip(units,a[f'{model}-{method}-top4-{j}'][:,1]) if h}
assert seen==expected and len(outside)==3
print('PASS conditions',checked,'top4_budget_records',len(seen),'nonrain_distinct_groups',len(outside),'release_subsets',len(seen)*16)
