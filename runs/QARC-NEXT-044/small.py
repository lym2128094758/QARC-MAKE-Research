"""Combinatorial certificate checker independent of the LP and of QARC solvers.
Small finite proof exercises only. Not empirical observations.
"""
import json,hashlib,gzip
from pathlib import Path
from itertools import combinations,product
from fractions import Fraction as F
root=Path(__file__).resolve().parent
def sub(H):
    for i in range(1,len(H)+1):yield from combinations(H,i)
def distance(a,b):return (a^b).bit_count()
def verify(f,k):
    n=len(f)
    u=max(F(sum(distance(i,j) for i in f),n) for j in f)
    pair=next(((i,j) for i,j in combinations(f,2) if distance(i,j)==4),None)
    q=pair or f
    l=min(F(sum(distance(i,j) for i in q),len(q)) for j in f)
    assert l==u
    # Direct regret game with a shared true vector. No stochastic labels generated.
    for b in (F(1,4),F(1,2),F(1),F(2),F(4)):
        worst=F(0)
        for y in range(1<<k):
            loss=[(i&y).bit_count()+b*(((1<<k)-1)&~i&~y).bit_count() for i in f]
            worst=max(worst,sum(loss)/n-min(loss))
        assert worst==(1+b)*u/2
    return u
def feasible(mask,k,edges,s,eps,tau):
    # Displayed vertices fixed, all withdrawn receive their background interval.
    lo=[max(0,x-tau) if mask>>i&1 else x for i,x in enumerate(s)]
    hi=[min(100,x+tau) if mask>>i&1 else x for i,x in enumerate(s)]
    for a,b in sorted(edges,reverse=True):
        lo[a]=max(lo[a],lo[b]-eps)
    if not all(l<=h for l,h in zip(lo,hi)):return False
    assert all(lo[b]-lo[a]<=eps for a,b in edges)
    return True
def check():
    counts={}
    for k in range(1,5):
        cnt=0
        for r in range(k+1):
            for f in sub([m for m in range(1<<k) if m.bit_count()==r]):
                verify(f,k);cnt+=1
        counts[k]=cnt
    # Mathematical counterexample with positive tolerances and a single connected DAG.
    k=5;edges=[(0,2),(0,3),(0,4),(1,2),(1,3),(2,3)]
    s=[45,45,60,75,60]
    good=[i for i in range(1<<k) if feasible(i,k,edges,s,10,20)]
    assert all(31^(1<<j) in good for j in range(5))
    opt=[i for i in good if i.bit_count()==min(map(int.bit_count,good))]
    assert opt==[7,11,13,28]
    # The distance game has a pure centre and a two-point lower certificate.
    avg=max(F(sum(distance(i,j) for j in opt),len(opt)) for i in opt)
    upper=max(distance(13,j) for j in opt)
    lower=min(F(distance(i,7)+distance(i,28),2) for i in opt)
    assert upper==lower==2 and avg==F(5,2)
    print('PROOF EXERCISE k=1..4 families:',counts,'total',sum(counts.values()),'all five cost ratios checked')
    print('k=5 mathematical case: edges',edges,'s/100',s,'all feasible',good,'opt',opt,'uniform',avg/5,'optimum',lower/5)
    # Stronger witness on a genuinely rooted, single-parent tree. No direct
    # shortcut edges, so each path tolerance is the sum along that tree.
    edges=[(0,1),(0,2),(1,3),(3,4)]
    s=[30,40,45,55,70]
    good=[i for i in range(32) if feasible(i,5,edges,s,10,20)]
    assert all(31^(1<<j) in good for j in range(5))
    opt=[i for i in good if i.bit_count()==min(map(int.bit_count,good))]
    assert opt==[11,19,25,28]
    avg=max(F(sum(distance(i,j) for j in opt),len(opt)) for i in opt)
    upper=max(distance(25,j) for j in opt)
    lower=min(F(distance(i,11)+distance(i,28),2) for i in opt)
    assert upper==lower==2 and avg==F(5,2)
    print('k=5 tree mathematical case:',edges,'s/100',s,'all feasible',good,'opt',opt,'uniform',avg/5,'optimum',lower/5)
    report=json.loads((root/'game.json').read_bytes())
    path=root.parent/'QARC-NEXT-045'/'decisions.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==report['input_sha256']
    families=set()
    for cert in report['certificates']:
        f=cert['masks'];k=cert['k'];u=verify(f,k)
        assert F(cert['mixed'])==F(cert['uniform'])==u/k
        for key,op in [('primal',max),('dual',min)]:
            v=list(map(F,cert[key]))
            assert len(v)==len(f) and min(v)>=0 and sum(v)==1
            assert op(sum(w*distance(i,j) for w,j in zip(v,f)) for i in f)==u
        families.add(tuple(f))
    records=list(map(json.loads,gzip.open(path)))
    assert {tuple(sorted(a['opt'])) for a in records}==families
    assert len(records)==918
    print('HISTORICAL CERTIFICATES',len(families),'LP-free rational checks PASS')
if __name__=='__main__':check()
