"""Exact independent loss check of the disjoint-swap disclosure gap. No LP."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')
def run(t):
    k=2*t;R=(1<<t)-1;U=(1<<k)-1
    A=[R]+[R^(1<<i)^(1<<(t+i)) for i in range(t)]
    def losses(y):
        L=[(y&r).bit_count()+(U&~(y|r)).bit_count() for r in A]
        return [x-min(L) for x in L]
    M=[losses(y) for y in range(U+1)];assert max(z[0] for z in M)==2
    # Two untouched swaps give value two against an adverse transcript. Choose
    # all other pairs tied (or all adverse, as checked here). A transcript
    # forcing an improving pair can reduce risk, so this lower bound
    # applies to the worst completion (choose the common all-adverse transcript).
    pairs=0
    for i in range(t):
        for j in range(i):
            a,b=M[U^A[i+1]],M[U^A[j+1]]
            assert min(x+y for x,y in zip(a,b))==4
            pairs+=1
    values=[]
    for mask in range(1<<(t-1)):
        indices=[j+1 for j in range(t-1) if mask>>j&1];h=len(indices)
        denom=(2*h+1) if h else 2
        weights=[int(not h)]+[2*int(j in indices) for j in range(1,t)]+[1]
        assert sum(weights)==denom
        upper=max(sum(x*w for x,w in zip(M[y],weights)) for y in range(mask,U+1,1<<(t-1)))
        # Unknown pair choice best or one revealed favorable pair best.
        def truth(which):
            a=mask | (int(which==t)<<(t-1))
            b=sum((j!=which)<< (j-1) for j in range(1,t+1))
            return a|(b<<t)
        if h:
            lower=min(sum(M[truth(i)][j] for i in indices)+(h+1)*M[truth(t)][j] for j in range(t+1))
            assert F(lower,2*h+1)==F(upper,denom)
        else:
            assert min(x+y for x,y in zip(M[truth(0)],M[truth(t)]))==upper
        values.append(F(upper,denom*k))
    assert max(values)==F(2*(2*t-2),(2*t-1)*k)
    if t>=3:
        # Uniformly query one of the first t coordinates. Adversary fixes truth before draw.
        upper=max(sum(z[i+1 if y>>i&1 else 0] for i in range(t)) for y,z in enumerate(M))
        lower=min(sum(min(sum(M[y][j] for y in [U^r for r in A[1:]] if y>>i&1==bit)
                          for j in range(t+1)) for bit in [0,1]) for i in range(k))
        assert lower==upper==2*(t-1)
    return dict(t=t,k=k,masks=A,truths=U+1,untouched_pairs=pairs,
        deterministic_through_t_minus_2=str(F(2,k)),deterministic_t_minus_1=str(max(values)),
        last_stage=[str(v) for v in values],hidden_random_one=str(F(upper,t*k)) if t>=3 else None)
if __name__=='__main__':
    out=[run(t) for t in range(2,9)]
    (H/'swaps.json').write_text(json.dumps(dict(scenarios=out,sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()),indent=2)+'\n',encoding='utf8')
    print('PASS t=2..8',sum(x['truths'] for x in out),'truths',sum(len(x['last_stage']) for x in out),'last-stage transcripts')
