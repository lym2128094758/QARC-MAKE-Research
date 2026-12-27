"""Retrospective finite-game check, following Mastin, Jaillet and Chin (2014).
Only reads the archived historical opt masks, never chooses from test labels.
Example: python -I runs/QARC-NEXT-044/game.py
"""
from pathlib import Path
from fractions import Fraction as F
import json,gzip,hashlib,sys,collections,functools
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
source=here.parent/'QARC-NEXT-045'/'decisions.gz'
def dot(a,b):return sum(x*y for x,y in zip(a,b))
@functools.lru_cache(None)
def solve(family,k):
    # Values in units of one symmetric-difference bit, before dividing by k.
    assert len({a.bit_count() for a in family})==1 and len(set(family))==len(family)>0
    truth=range(1<<k)
    L=[[((m^((1<<k)-1))^y).bit_count() for m in family] for y in truth]
    payoff=[[z-min(row) for z in row] for row in L]
    D=[[(a^b).bit_count() for a in family] for b in family]
    # For each comparator b the adverse truth is y=complement(b).
    # The ideal comparator retains exactly its positives.
    # Thus the regret payoff has each row of D. All other rows are dominated.
    assert all(r in payoff for r in D)
    assert all(any(all(x<=z for x,z in zip(r,d)) for d in D) for r in payoff)
    n=len(family)
    result=linprog([0]*n+[1],A_ub=[d+[-1] for d in D],b_ub=[0]*n,
                   A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
    assert result.success
    rat=lambda x:tuple(F(float(t)).limit_denominator(10**6) for t in x)
    w=rat(result.x[:-1]); dual=rat(-result.ineqlin.marginals)
    assert min(w+dual)>=0 and sum(w)==sum(dual)==1
    val=max(dot(w,d) for d in D)
    assert min(dot(dual,d) for d in D)==val==max(dot(w,r) for r in payoff)
    det=min(map(max,D))
    unif=max(F(sum(d),n) for d in D)
    assert val<=min(det,unif)
    return det,unif,val,w,dual
def main():
    agg=collections.defaultdict(collections.Counter);cases=set();focus=[]
    rows=list(map(json.loads,gzip.open(source)))
    for row in rows:
        assert row['group'] in ('historic','transfer043')
        k=len(row['q']); assert k==4
        f=tuple(sorted(row['opt'])); key=(row['group'],row['b'])
        det,uni,v,w,du=solve(f,k)
        cases.add((f,k)); z=agg[key];z.update(dict(n=1,multiple=int(len(f)>1),better_than_det=int(v<det),better_than_uniform_opt=int(v<uni),uniform_worse_than_det=int(uni>det)))
        if row['key']=='994117f70d3655840a59':
            focus.append(dict(delta=row['b'],masks=f,det=str(F(det,k)),uniform=str(uni/k),mixed=str(v/k)))
    assert len(rows)==918
    def witness(f,k):
        d,u,v,w,z=solve(f,k)
        return dict(k=k,masks=f,det=str(F(d,k)),uniform=str(u/k),mixed=str(v/k),primal=list(map(str,w)),dual=list(map(str,z)))
    # Falsification of an algebraic shortcut, not a QARC instance.
    family=(3,5,9,18,34)
    vertex=[tuple(m>>j&1 for j in range(6)) for m in family]
    x=(F(1,2),)*2+(F(1,4),)*4
    assert all(sum(F(r[j],4) for r in vertex[1:])==x[j] for j in range(6))
    assert min(dot(x,r) for r in vertex)==dot(x,x)==F(3,4)
    assert min(dot(vertex[0],r) for r in vertex)==1
    record=dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),units='one contract per row, symmetric unit costs per query slot, unrestricted binary completion BEFORE drawing an action, all truth suppressed; repeated images are not independent',
                results={f'{g}:{b}':dict(v) for (g,b),v in agg.items()},case=focus,
                certificates=[witness(f,k) for f,k in sorted(cases)],
                mathematical_counterexample_only=dict(family=family,k=6,projection_min_overlap='3/4',attainable_min_overlap='1'))
    out=here/'game.json'
    if '--write' in sys.argv and not out.exists():out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    else:
        # LP bases may differ between solvers. Compare the game values and
        # audit both stored strategies exactly, without requiring a specific basis.
        old=json.loads(out.read_bytes())
        current=json.loads(json.dumps(record))
        for snapshot in (old,current):
            for cert in snapshot['certificates']:
                f=cert['masks']
                for name,extreme in [('primal',max),('dual',min)]:
                    probs=list(map(F,cert.pop(name)))
                    assert min(probs)>=0 and sum(probs)==1 and len(probs)==len(f)
                    assert extreme(sum(w*(i^j).bit_count() for w,i in zip(probs,f)) for j in f)==F(cert['mixed'])*cert['k']
        assert old==current
    print(record['results'],record['case'],len(cases),'PASS')
if __name__=='__main__':main()
