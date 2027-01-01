"""Check each full optimal family by a different raw-edge recursion with state merging.
All supplied graphs have a topologically ordered elimination available via min frontier.
We branch over K/E/W and propagate lower bounds from processed children.
"""
from pathlib import Path
from graphlib import TopologicalSorter
import json,copy,sys,collections
H=Path(__file__).resolve().parent
def families(c):
    n=len(c['s']);b=c['b'];eps=c['eps'];tau=c['tau']
    assert c['q']==c['editable']==list(range(n)) and c['scale']==100
    kids={i:set() for i in range(n)};parents={i:set() for i in range(n)}
    for a,z in c['edges']:kids[a].add(z);parents[z].add(a)
    if c['kind'].startswith('tree'):assert len(c['edges'])==n-1 and all(len(x)<=1 for x in parents.values())
    # Child-first depth-first topological order, preserving contiguous groups.
    unprocessed=set(range(n));D={(0,()):(0,1)}
    while unprocessed:
        i=min(v for v in unprocessed if not kids[v]&unprocessed);unprocessed.remove(i)
        d={};s=c['s'][i]
        for (u,pre),(loss,previous) in D.items():
            vals=dict(pre);need=vals.pop(i,0)
            for e,w,l,h in [(0,0,s,s),(1,0,0,100),(0,1,s-tau,s+tau)]:
                if u+e>b:continue
                y=max(0,l,need)
                if y>min(h,100):continue
                state=vals.copy()
                for p in parents[i]:state[p]=max(state.get(p,0),y-eps)
                key=(u+e,tuple(sorted(state.items())))
                best,sets=d.get(key,(n+1,0))
                if loss+w>best:continue
                if loss+w<best:sets=0
                sets+=previous
                d[key]=(loss+w,sets)
        D=d
    best=min(l for l,f in D.values())
    return best,sum(f for l,f in D.values() if l==best)
def check(c):
    best,count=families(c)
    assert len(set(c['F']))==count and all(r.bit_count()==best for r in c['F']) and c['F']==sorted(r for r,e,x in c['witnesses'])
    for r,e,x in c['witnesses']:
        assert not r&e and e.bit_count()<=c['b']
        assert len(x)==len(c['s']) and all(0<=v<=100 and (e>>i&1 or abs(v-c['s'][i])<=c['tau']*(r>>i&1)) for i,v in enumerate(x))
        assert all(x[b]-x[a]<=c['eps'] for a,b in c['edges'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    rows=json.loads((H/'instances.json').read_bytes())
    for c in rows:check(c)
    print('PASS',len(rows),'families',sum(len(c['F']) for c in rows),'witnesses')
    for mode in ['omit','corrupt']:
        c=copy.deepcopy(rows[-1])
        if mode=='omit':c['F'].pop()
        else:c['witnesses'][0][2][0]=101
        try:check(c)
        except AssertionError:print('rejected',mode)
        else:raise AssertionError(mode)


