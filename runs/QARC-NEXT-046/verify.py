"""Independent raw-edge exhaustive checker. Finite fixtures test theorems only."""
from collections import Counter
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
import json,sys,time
H = Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from tree_dp import optimum
from projection import shortest,positive,solve
if not __debug__: raise RuntimeError("enable assertions")


def direct(score,edges,Q,tau,S):
    """No paths, no matching. Relax lower endpoints via original edges only."""
    table = {}
    for roles in product('fwe',repeat=len(Q)):
        R = frozenset(i for i,r in zip(Q,roles) if r=='w')
        E = frozenset(i for i,r in zip(Q,roles) if r=='e')
        if R in table and table[R]<=len(E):continue
        lo = [max(0,x-tau) for x in score]
        hi = [min(S,x+tau) for x in score]
        for i in Q:
            if i in E:lo[i],hi[i]=0,S
            elif i not in R:lo[i]=hi[i]=score[i]
        for _ in range(len(score)):
            changed = False
            for i,j,w in edges:
                if lo[i] < lo[j]-w:
                    lo[i] = lo[j]-w;changed=True
            if not changed:break
        if all(l<=h for l,h in zip(lo,hi)):
            assert all(lo[j]-lo[i]<=w for i,j,w in edges)
            table[R]=len(E)
    return table


def sets(fam):
    return sorted(sorted(x) for x in fam)


def check(q,gaps,tau,b,all_R):
    eligible = {r for r,edits in all_R.items() if edits<=b}
    size = min(map(len,eligible),default=None)
    truth = {r for r in eligible if len(r)==size}
    f = solve(q,gaps,tau,b)
    assert f.r==size and f.enumerate_small()==truth
    if not truth:
        assert f.backbone() is None and not f.exists() and f.upper is None
        return truth
    M,P = frozenset.intersection(*truth),frozenset.union(*truth)
    assert f.backbone()==dict(M=M,P=P,K=set(q)-P,U=P-M)
    assert len(truth)<=f.upper and (M==P)==(len(truth)==1)
    for i,j in combinations(q,2):
        assert f.swap(i,j)==any(i in r and j not in r and (r-{i})|{j} in truth for r in truth)
        assert f.exists([i],[j])==any(i in r and j not in r for r in truth)
    if all(x<=tau for _,_,x in gaps):
        m = min(len(r) for r,e in all_R.items() if not e)
        covers = [r for r,e in all_R.items() if e==0 and len(r)==m]
        assert truth=={frozenset(u) for r in covers for u in combinations(r,max(0,m-b))}
    return truth


def graph4():
    # Natural topological order; all labelled DAGs up to relabelling, uniform + heterogeneous edges.
    for n in range(1,5):
        pairs = list(combinations(range(n),2))
        for bits in product((0,1),repeat=len(pairs)):
            for scheme in (0,1):
                edges = [(a,b,1 if not scheme else (a+2*b)%3) for (a,b),v in zip(pairs,bits) if v]
                yield n,edges


def unit():
    counts = Counter()
    for n,edges in graph4():
        forest = len({j for _,j,_ in edges})==len(edges)
        dist = shortest(n,edges)
        for score in product((0,4),repeat=n):
            gaps = positive(score,dist)
            for tau in (0,2,4):
                for qflags in product((0,1),repeat=n):
                    q = [i for i,v in enumerate(qflags) if v]
                    all_R = direct(score,edges,q,tau,4)
                    prev = None
                    for b in range(len(q)+1):
                        truth = check(q,gaps,tau,b,all_R)
                        if forest:
                            assert optimum(score,edges,q,tau,4,b)==min(map(len,truth),default=None)
                            counts['tree_dp']+=1
                        counts['contracts']+=1
                        counts['feasible' if truth else 'infeasible']+=1
                        counts['tied']+=len(truth)>1
                        if prev and next(iter(prev)):
                            assert truth and len(next(iter(truth)))<len(next(iter(prev)))
                        prev = truth
    return counts


def examples():
    examples = {}
    def add(tag,score,edges,tau,S=10):
        q = list(range(len(score)))
        table = direct(score,edges,q,tau,S)
        gaps = positive(score,shortest(len(q),edges))
        vals = [check(q,gaps,tau,b,table) for b in range(len(q)+1)]
        examples[tag] = dict(scale=S,scores=score,edges=edges,tau=tau,positive=gaps,
            feasible_min_edits_by_R=[[sorted(r),e] for r,e in table.items()],
            all_optima_by_budget=list(map(sets,vals)))
        return vals
    for b in range(4):
        h = b+2
        vals = add('disconnected_at_'+str(b),[3]*h+[5]*h,[(i,i+1,0) for i in range(2*h-1)],2)
        assert all(len(i)==2 for i in vals[b]) and len(vals[b])==h*(h-1)
        assert all(max(i)<h or min(i)>=h for i in vals[b])
    x = add('severe_two',[0,4],[(0,1,1)],2)
    assert sets(x[0])==[[0,1]] and sets(x[1])==[[]]
    add('withdrawn_edit_not_monotone',[0,4,4],[(0,1,1),(0,2,1)],2)
    got = dict((tuple(r),e) for r,e in examples['withdrawn_edit_not_monotone']['feasible_min_edits_by_R'])
    assert got[()]==1 and got[0,]==2 and got[0,1]==1
    add('hard',[0,6],[(0,1,1)],2)
    assert not examples['hard']['all_optima_by_budget'][0]
    u = add('non_nested',[0,2,4,4],[(0,1,1),(1,2,0),(1,3,0)],2)
    assert sets(u[0])==[[0,2,3]] and sets(u[1])==[[1]]
    # Same tie count, very different semantic diameters.
    add('two_ties_one_swap',[3,5,3,3],[(0,1,0)],2)
    for n in (1,2,3,4,5):
        add('sharp_count_'+str(n),list(range(n)),[(i,i+1,0) for i in range(n-1)],10)
    return examples


def main():
    t = time.perf_counter()
    ex = examples()
    counts = unit()
    digest = {p.name:sha256(p.read_bytes()).hexdigest() for p in (H/'projection.py',H/'verify.py',H/'tree_dp.py')}
    out = dict(scope='mathematical fixtures, not empirical data',counts=counts,examples=ex,code=digest)
    target=H/'finite.json'
    if '--check' in sys.argv:
        assert json.loads(target.read_bytes())==json.loads(json.dumps(out))
    else:target.write_text(json.dumps(out,indent=1)+'\n',encoding='utf8')
    print('PASS',counts,'fixtures only',len(ex),'runtime',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
