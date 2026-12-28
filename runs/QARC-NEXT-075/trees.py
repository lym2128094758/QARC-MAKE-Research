"""Constructed mathematical examples. Not observations from model scores."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import S,T,E,raw,edge_order,minimizers,shape,semantic,emit
from itertools import combinations
out=[]
for n in [5,6]:
    # Complete conflict graphs K_(n-2) and K_2, connected by one harmless edge.
    # 25*2^40 is divisible by 100.
    s=[40+15*i for i in range(n-2)]+[30,45]
    s=[x*S//100 for x in s];q=list(range(n))
    for link in [False,True]:
        edges=[(i,i+1) for i in range(n-3)]+[(n-2,n-1)]+([(0,n-2)] if link else [])
        w,lo=raw(s,q,edge_order(n,edges))
        assert all(w[((1<<n)-1)^(1<<j)][0]==0 for j in q)
        assert 0 in w and w[0][0].bit_count()==n-2
        for b in range(n-1):
            A=minimizers(w,b);r=n-2-b
            theorem=tuple(sorted(sum(1<<x for x in c) for c in combinations(q,r) if not {n-1,n-2}.issubset(c) and not set(range(n-2)).issubset(c)))
            assert A==theorem
            game=semantic(A,n)
            cert={}
            for R,(e,l) in w.items():
                if e.bit_count()>b:continue
                x=lo[:,l].tolist()
                assert all(x[v]-x[u]<=E for u,v in edges)
                assert all(0<=z<=S and (e>>j&1 or abs(z-s[j])<=(T if R>>j&1 else 0)) for j,z in enumerate(x))
                cert[str(R)]=dict(E=e,x=x)
            out.append(dict(source='CONSTRUCTED_MATH_ONLY',query=q,scale=S,s=s,edges=edges,eps=E,tau=T,b=b,all_single_fixed=True,shape=shape(A,n),game=game,feasible=cert))
            if b==1:print(n,link,len(A),shape(A,n),game['u'],game['opt'])
# Another tree, with one background root and n-2 forced queries. Top-n selected.
for n in (5,6):
    s=[80*S//100]*(n-2)+[60*S//100,75*S//100,45*S//100]
    q=list(range(n));edges=[(n,j) for j in range(n-1)]+[(n-2,n-1)]
    assert set(sorted(range(len(s)),key=lambda i:-s[i])[:n])==set(q)
    w,lo=raw(s,q,edge_order(n+1,edges))
    assert all(w[((1<<n)-1)^(1<<j)][0].bit_count()<=1 for j in q)
    assert w[0][0].bit_count()==n-1
    for b in range(1,n):
        r=n-1-b;A=minimizers(w,b)
        assert A==tuple(sorted(sum(1<<x for x in c) for c in combinations(q,r) if not {n-1,n-2}.issubset(c)))
        game=semantic(A,n);cert={}
        for R,(e,l) in w.items():
            if e.bit_count()<=b:cert[str(R)]=dict(E=e,x=lo[:,l].tolist())
        out.append(dict(source='CONSTRUCTED_MATH_ONLY_FORCED',query=q,scale=S,s=s,edges=edges,eps=E,tau=T,b=b,all_single_fixed=False,shape=shape(A,n),game=game,feasible=cert))
        print('forced',n,b,len(A),game['u'],game['opt'])
emit('trees.json',out)
