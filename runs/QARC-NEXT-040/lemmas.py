"""Finite checks of mathematical counterexamples. These data are not empirical observations."""
import itertools,math,collections
if not __debug__:raise RuntimeError('assertions required')
def legal(score,edges,Q,free):
    # Integer tenths; edge tolerance 1, background radius 2. All examples have depth one.
    low=[(0 if i in free else s) if i in Q else max(0,s-2) for i,s in enumerate(score)]
    high=[(10 if i in free else s) if i in Q else min(10,s+2) for i,s in enumerate(score)]
    for u,v in edges:high[v]=min(high[v],high[u]+1)
    return high if all(x<=y for x,y in zip(low,high)) else None
def pairwise(m):
    # One multiparent child, one independent pair, exactly two displayed leaves.
    c=m;other=m+1;d=m+2;Q={c,d};E=[(i,c) for i in range(m)]+[(other,d)]
    lost=[]
    for i in range(m):
        score=[8 if j==i else 4 for j in range(m)]+[8,4,8]
        assert all(legal(score,E,{v},{v}) for v in Q)
        assert all(not legal(score,E,Q,{v}) for v in Q)
        lost.append({j for j in range(m) if any(legal(score,[(j,c),(other,d)],Q,{v}) for v in Q)})
    assert lost==[{i} for i in range(m)] and all(len(set.union(*(lost[:i]+lost[i+1:])))==m-1 for i in range(m))
    return m
def layer(m):
    # m ranks; larger levels produce earlier, larger gaps; rows are all displayed.
    n=math.lcm(*range(1,m+1));edges=[];p=n;score=[10]*n
    for d in reversed(range(1,m+1)):
        for i in range(0,n,d):
            edges.extend((p,j) for j in range(i,i+d));score.append(m-d);p+=1
    assert max(score[n:])<9
    chosen=set();uncovered=set(edges)
    while uncovered:
        e=min(uncovered,key=lambda e:(score[e[0]],e))
        counts=collections.Counter(itertools.chain.from_iterable(uncovered))
        u=min(e,key=lambda j:(-counts[j],score[j],j))
        chosen.add(u);uncovered={e for e in uncovered if u not in e}
    assert len(chosen)==sum(n//d for d in range(1,m+1))
    q=set(range(p));assert chosen==q-set(range(n))
    assert legal(score,edges,q,set(range(n))) and legal(score,edges,q,chosen)
    assert len({u for u,v in edges[-n:]})==len({v for u,v in edges[-n:]})==n
    return n,len(chosen)
if __name__=='__main__':
    print('Mathematical unit fixtures only. Non-Helly order', [pairwise(m) for m in range(3,13)])
    print('layer (optimum,old greedy)',[layer(m) for m in range(1,7)])
