"""Exact symmetric minimax on downward projections of disjoint clique covers.
Unit costs, no known truth, all actions have cardinality r. Only standard library.
"""
from fractions import Fraction as F
from itertools import combinations
from collections import Counter,defaultdict
from pathlib import Path
from math import comb
from functools import lru_cache
import csv,json,gzip,io,sys
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(H))
from frontier import paths,digest,S
from orbits import base
if not __debug__:raise RuntimeError('assertions required')


def worst(g,r,x):
    """Maximum expected symmetric difference via r lowest occupied slots."""
    used=r;overlap=F(0)
    for val,cap in sorted((f/h,m) for (h,m),f in zip(g,x)):
        take=min(used,cap);overlap+=take*val;used-=take
    assert not used
    return 2*(r-overlap)


def uniform(g,r):
    """Exact counting, via polynomial multiplication. Includes position marginals."""
    def mul(a,b):
        out=[0]*(r+1)
        for i,u in enumerate(a):
            for j,v in enumerate(b[:r+1-i]):out[i+j]+=u*v
        return out
    polys=[[comb(h,j) for j in range(m+1)] for h,m in g]
    def coefficient(target):
        p=[1]
        for i,f in enumerate(polys):p=mul(p,[j*x for j,x in enumerate(f)] if i==target else f)
        return p[r]
    count=coefficient(None)
    return count,[F(coefficient(j),count) for j in range(len(g))]


def fill(g,r,t):
    """For a fixed threshold, fill in nonincreasing capacity density."""
    left=F(r);x=[]
    for h,m in g:
        y=min(left,F(m),h*t);x.append(y);left-=y
    for i,(h,m) in enumerate(g):
        y=min(m-x[i],left);x[i]+=y;left-=y
    assert not left and sum(x)==r
    f=t*r-sum(m*max(F(0),t-y/h) for y,(h,m) in zip(x,g))
    return f,tuple(x)


@lru_cache(maxsize=None)
def formula(g,r):
    assert g and all(0<m<=h for h,m in g) and 0<=r<=sum(m for _,m in g)
    assert list(g)==sorted(g,key=lambda z:-F(z[1],z[0]))
    points={F(0),F(1),*(F(m,h) for h,m in g)}
    # On each linear segment x can change at any saturated prefix equality.
    # For prefix j, all i<=j have density >= m_j/h_j. Below this threshold
    # the total requested there is t sum_{i<=j} h_i. Above it, peel caps
    # by walking backwards over possible active prefixes.
    for j in range(1,len(g)+1):
        capped=0
        for k in range(j,0,-1):
            t=F(r-capped,sum(h for h,_ in g[:k]))
            if 0<=t<=1:points.add(t)
            capped+=g[k-1][1]
    v,x=max(fill(g,r,t) for t in points)
    count,y=uniform(g,r)
    loss=2*(r-v)
    assert loss==worst(g,r,x)<=worst(g,r,y),(g,r,x,loss,worst(g,r,x),worst(g,r,y))
    return count,y,worst(g,r,y),x,loss
def sample(groups,x,uniform01,permutations):
    """Caller provides unbiased U in [0,1) and independent within-block permutations."""
    assert 0<=uniform01<1 and len(groups)==len(x)==len(permutations)
    t=uniform01;ans=set()
    for block,w,order in zip(groups,x,permutations):
        assert sorted(order)==sorted(block)
        before=int(t);t+=w
        ans.update(order[:int(t)-before])
    assert len(ans)==sum(x)
    return ans
def split(edges,core):
    E=[e for e in edges if not e&core]
    V=set().union(*E)
    groups=[(sorted(core),len(core))] if core else []
    while V:
        v=min(V)
        block=set().union(*(e for e in E if v in e))
        if any(e&block and e-block for e in E):return None
        if sum(e<=block for e in E)!=comb(len(block),2):return None
        groups.append((sorted(block),len(block)-1))
        V-=block
    return sorted(groups,key=lambda pair:-F(pair[1],len(pair[0])))

def main():
    groups=defaultdict(Counter)
    records=[];hashes={}
    for name in ['045','050']:
        src=R/('QARC-NEXT-'+name)
        data=R/'QARC-NEXT-051'/(name+'-marginal.csv')
        hashes[name]=[digest(p) for p in [src/'graphs.json',src/'contracts.gz',data]]
        with data.open(encoding='utf8') as f:
            D={(int(r['index']),int(r['k']),int(r['b'])):r for r in csv.DictReader(f)}
        graph=json.loads((src/'graphs.json').read_bytes())
        closure={d:paths(len(a),e) for d,(a,e) in graph.items()}
        for i,v in enumerate(map(json.loads,gzip.open(src/'contracts.gz'))):
            axis=graph[v['axis']][0];s=v['s']
            rank=sorted(range(len(s)),key=lambda j:(-s[j],axis[j]))
            G=[({x,y},s[y]-s[x]-S*h//10) for x,y,h in closure[v['axis']] if s[y]-s[x]>S*h//10]
            assert all(x<=2*S//5 for e,x in G)
            for k in [5,8,16,32]:
                q=set(rank[:k])
                M=set().union(*(e&q for e,x in G if x>S//5 and len(e&q)==1))
                if any(not e<=M for e,x in G if e<=q and x>S//5):continue
                m=int(D[i,k,0]['r'])
                edges=[e for e,x in G if e<=q]
                covers=base(edges,M,m)
                assert len(covers)==int(D[i,k,0]['upper'])
                core=frozenset.intersection(*covers)
                blocks=split(edges,core)
                if not blocks:continue
                g=tuple((len(a),cap) for a,cap in blocks)
                assert sum(a[1] for a in g)==m
                for b in range(4):
                    row=D[i,k,b]
                    assert row['key']==v['key'] and int(row['r'])==max(0,m-b)
                    r=int(row['r'])
                    size,y,u,x,z=formula(g,r)
                    assert int(row['upper'])==int(row['lower'])==size
                    assert abs(float(row['minimax_norm'])-float(z/k))<1e-7
                    assert abs(float(row['uniform_norm'])-float(u/k))<1e-7
                    assert int(row['improve'])==(u>z)
                    points={F(0),F(1)}
                    for l in range(1,len(x)+1):points.add((-sum(x[:l]))%1)
                    checks=[F(0)]*len(g)
                    for lo,hi in zip(sorted(points),sorted(points)[1:]):
                        ids=[e[0] for e in blocks]
                        got=sample(ids,x,lo,ids)
                        for j,(_,cap) in enumerate(blocks):
                            selected=len(got&set(ids[j]));assert selected<=cap
                            checks[j]+=selected*(hi-lo)
                    assert checks==list(x)
                    for gr in ['ALL',v['group']]:
                        groups[gr,k,b].update(covered=1,improved=int(u>z),extra=int(m>len(core)+1),
                            extra_win=int(u>z and m>len(core)+1))
                    records.append(dict(source=name,index=i,k=k,b=b,blocks=[[nodes,cap] for nodes,cap in blocks],
                        uniform_mass=list(map(str,y)),optimal_mass=list(map(str,x)),uniform=str(u/k),value=str(z/k)))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,['group','k','b',*next(iter(groups.values()))],lineterminator='\n');w.writeheader()
    for (gr,k,b),x in sorted(groups.items()):w.writerow(dict(group=gr,k=k,b=b,**x))
    p=H/'capacity.csv';h=H/'capacity.json.gz'
    payload=dict(inputs=hashes,cells=records)
    if '--check' in sys.argv:
        assert p.read_text(encoding='utf8')==buf.getvalue() and json.load(gzip.open(h))==payload
    else:
        p.write_bytes(buf.getvalue().encode())
        with gzip.GzipFile(str(h),'wb',mtime=0) as out:out.write(json.dumps(payload,separators=(',',':')).encode())
    print('PASS',sum((v for (gr,k,b),v in groups.items() if gr=='ALL'),Counter()),formula.cache_info())
if __name__=='__main__':main()
