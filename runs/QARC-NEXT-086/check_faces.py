"""No LP or DP imports. Exact verification of rank, coordinate bounds, alternative witnesses."""
from pathlib import Path
from fractions import Fraction as F
import json,collections
H=Path(__file__).resolve().parent
def independent(rows):
    # Exact Gram-Schmidt on the forced rows.
    basis=[]
    for r in rows:
        v=list(map(F,r))
        for u in basis:
            c=sum(a*b for a,b in zip(v,u))/sum(y*y for y in u)
            v=[a-c*b for a,b in zip(v,u)]
        if any(v):basis.append(v)
    return len(basis)
def main():
    if not __debug__:raise RuntimeError()
    cnt=collections.Counter()
    for g,z in json.loads((H/'faces.json').read_bytes()).items():
        k,A=g.split(':');a=list(map(int,A.split('.')));m=len(a);v=F(z['value'])*int(k)
        D=[[(u^t).bit_count() for t in a] for u in a]
        def vec(w):return [sum(i*j for i,j in zip(r,w,strict=True)) for r in D]
        p,q=([F(x) for x in z[t]] for t in ('p','q'))
        assert min(p+q)>=0 and sum(p)==sum(q)==1 and max(vec(p))==min(vec(q))==v
        if 'alternative' in z:
            x=list(map(F,z['alternative']));assert min(x)>=0 and sum(x)==1 and max(vec(x))==v and x!=p
            cnt['multiple']+=1;continue
        if 'bounds' in z:
            assert sorted((j,s) for j,s,y,t in z['bounds'])==[(i,s) for i in range(m) for s in (-1,1)]
            for j,s,y,t in z['bounds']:
                y=list(map(F,y));assert min(y)>=0 and F(t)-v*sum(y)==s*p[j]
                assert all(x+s*int(i==j)>=F(t) for i,x in enumerate(vec(y)))
        else:
            eq=[[1]*m]+[D[i] for i,x in enumerate(q) if x]+[[int(i==j) for j in range(m)] for i,x in enumerate(vec(q)) if x>v]
            assert independent(eq)==m
        cnt['unique']+=1
    print('PASS',dict(cnt))
if __name__=='__main__':main()
