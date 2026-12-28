"""Exhaust inverse feasibility under all unary / weak / strong pair requirements."""
from itertools import combinations
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent

def search(n,F,b,alphabet):
    # C(R,E) = all allowed constraints satisfied by one witness. A feasible system is
    # a subset of their intersection over target R's. Reject if a forbidden R has
    # a witness even at the strongest intersection.
    allm=range(1<<n)
    r=F[0].bit_count()
    assert all(u.bit_count()==r for u in F)
    single=[1<<i for i in range(n)]
    pairs=[sum(t) for t in combinations(single,2)]
    constraints=[(m,1) for m in single+pairs]+[(m,2) for m in pairs]
    if alphabet=='weak':constraints=[(m,1) for m in pairs]
    if alphabet=='unary_weak':constraints=[(m,1) for m in single+pairs]
    top=(1<<len(constraints))-1
    def allowed(R):
        return {sum(1<<i for i,(m,d) in enumerate(constraints) if m&E or (R&m).bit_count()>=d)
              for E in allm if not E&R and E.bit_count()==b}
    bad=set().union(*(allowed(R) for R in allm if R not in F and R.bit_count()<=r))
    pool={top}
    log=[]
    for R in F:
        step=allowed(R)
        pool={x&y for x in pool for y in step}
        count=len(pool)
        pool={x for x in pool if not any(x&y==x for y in bad)}
        log.append([R,count,len(pool)])
        if not pool:break
    return dict(n=n,family=F,b=b,alphabet=alphabet,log=log,intersections=len(pool),
       example=[constraints[i] for i in range(len(constraints)) if min(pool)>>i&1] if pool else None)

def main():
    F=[3,5,6,9,18,36]
    G=[7,14,21,35]
    results=[search(6,rows,b,kind) for rows in [F,[63^m for m in F],G,[63^m for m in G]] for b in range(7-rows[0].bit_count()) for kind in ['weak','unary_weak','all']]
    for res in results:print(res['family'][0],res['b'],res['alphabet'],res['intersections'],res['example'])
    out=D/'inverse.json'
    if '--check' in sys.argv:assert json.loads(out.read_bytes())==json.loads(json.dumps(results))
    else:out.write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
