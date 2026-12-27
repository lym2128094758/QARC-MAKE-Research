"""Independent batched min-sum elimination of published event factors. Does not import study.py."""
import json,hashlib,gzip,itertools,csv,math
from pathlib import Path
from collections import Counter
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent
E=H.parents[1]/'QARC-NEXT-018/evidence'
F=H.parents[1]/'QARC-NEXT-016'
def read(p):return json.loads(p.read_bytes())
def csvrows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def rows(p):
    with gzip.open(p,'rb') as f:yield from map(json.loads,f)
def dig(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
plan=read(H/'PLAN.json')
def totals(book,counts,sizes):
    factors={}
    for d,m in book:
        shape=tuple(sizes[v] for v in d)+(1,)
        a=np.asarray(m,dtype=np.int64).reshape(shape)
        key=d
        item=(1-a)*counts[book[d,m]]
        factors[key]=factors.get(key,0)+item
    if not factors:return 0
    while any(factors):
        keys=set().union(*factors)
        def connected(v):return tuple(sorted(set().union(*(g for g in factors if v in g))))
        v=min(keys,key=lambda x:(len(connected(x)),x))
        nodes=connected(v);summed=0
        for scope in list(factors):
            if v in scope:
                summed=summed+factors.pop(scope).reshape(tuple(sizes[w] if w in scope else 1 for w in nodes)+(-1,))
        reduced=tuple(t for t in nodes if t!=v)
        factors[reduced]=factors.get(reduced,0)+summed.min(axis=nodes.index(v))
    return factors[()]
def evaluate(records,weights,sizes):
    # Collapse identical truth masks by summing per-draw record weights.
    ix={};slots=[]
    for i,(scope,mask) in enumerate(records):
        if not scope:
            assert mask==[1]
            continue
        key=tuple(scope),tuple(mask)
        if key not in ix:ix[key]=len(slots);slots.append(weights[i].copy())
        else:slots[ix[key]]+=weights[i]
    return totals(ix,slots,sizes)
def inspect(tag,groups,weights):
    p=read(E/(tag+'.json'));out=next((H/'evidence').glob(tag+'-*'))
    events=p['records'];book={(c,u):(vs,mask) for c,u,q,z,vs,mask in rows(F/'followup/factors.jsonl.gz')}
    ix={v:i for i,v in enumerate(groups)};where=np.asarray([ix[u] for c,u,*_ in events])
    w=weights[:,where].T
    sizes=Counter(v for u,v in p['edges']);keys=[book[c,u] for c,u,*_ in events]
    shared=evaluate(keys,w,sizes);cells=np.zeros(len(weights),dtype=int)
    for z in p['audit']:
        ids=[i for i,r in enumerate(events) if r[0]==z['cell']]
        cells+=evaluate([keys[i] for i in ids],w[ids],sizes)
    boot=csvrows(out/'bootstrap.csv')
    assert len(boot)==1000
    for i,r in enumerate(boot):
        assert hashlib.sha256(weights[i].astype('<i8').tobytes()).hexdigest()==r['weights_sha']
        assert int(w[:,i].sum())==int(r['K']) and int(r['shared'])==shared[i] and int(r['per_cell'])==cells[i]
        assert int(r['extra'])==shared[i]-cells[i] and float(r['shared_rate'])==shared[i]/int(r['K'])
    hold=csvrows(out/'holdout.csv');data=read(out/'assignments.json')
    choice={r['hash']:r for r in data['forests']}
    for f in choice.values():
        assert dig(f['selected'])==f['hash'] and len(f['selected'])==len(sizes)
        sel={p['edges'][e][1]:p['edges'][e][0] for e in f['selected']}
        assert len(sel)==len(sizes)
        opts={b:sorted([i for i,j in p['edges'] if j==b],key=p['axis'].__getitem__) for b in sizes}
        lost=[]
        for i,(vs,mask) in enumerate(keys):
            offset=0
            for v in vs:offset=offset*sizes[v]+opts[v].index(sel[v])
            if not mask[offset]:lost.append(i)
        assert lost==f['lost']
    for j,split in enumerate(data['splits']):
        eval_ids=set(split['heldout']);subset=np.array([u in eval_ids for c,u,*_ in events])
        k=int(subset.sum())
        assert len(eval_ids)==600 and dig(sorted(set(groups)-eval_ids))==split['train_sha']
        seeded=np.random.default_rng(split['seed']).permutation(3000)
        assert set(np.array(groups)[seeded[-600:]])==eval_ids
        train=evaluate(keys,(~subset)[:,None].astype(int),sizes)
        test=evaluate(keys,subset[:,None].astype(int),sizes)
        for r in hold:
            if int(r['seed'])!=split['seed']:continue
            f=choice[r['forest_sha']];loss=int(subset[f['lost']].sum())
            assert int(r['K'])==k and int(r['test_loss'])==loss and int(r['regret'])==loss-test[0]
            assert int(r['train_loss'])==len(f['lost'])-loss
            if r['method'].startswith('trained'):assert train[0]==int(r['train_loss'])
    print(tag,'bootstrap',len(boot),'cell reoptimizations',len(p['audit'])*len(boot),'forests',len(choice),'holdout rows',len(hold),'all matched')
if __name__=='__main__':
    groups=sorted({r[1] for r in rows(F/'evidence/members.jsonl.gz') if r[0]==25})
    assert len(groups)==3000
    cfg=plan['bootstrap'];rng=np.random.default_rng(cfg['seed'])
    weights=np.array([np.bincount(rng.integers(3000,size=3000),minlength=3000) for _ in range(cfg['count'])])
    for t in plan['scope']:inspect(t,groups,weights)
