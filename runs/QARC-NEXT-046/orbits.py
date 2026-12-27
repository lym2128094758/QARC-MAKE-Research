"""Two-orbit minimax theorem. Independent reconstruction using branching on uncovered edges."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
from math import comb
from itertools import combinations
import gzip,csv,json,io,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from frontier import paths,digest,S
if not __debug__:raise RuntimeError('assertions required')
R=H.parent
t=S//5
eps=S//10

def optimum(c,h,r):
    assert h>=2 and c>=0 and 0<=r<=c+1
    if r==0:return 1,F(0),F(0),F(0),F(0)
    if r==c+1:
        v=2*(1-F(1,h))
        return h,F(1),F(1),v,v
    a=comb(c,r)
    b=h*comb(c,r-1)
    pu=F(b,a+b)
    best=F(0) if c<h*(r-1) else (pu if c==h*(r-1) else F(h*r,c+h))
    def pay(p):
        q=(r-p)/c
        return 2*(r-min(r*q,(r-1)*q+p/h))
    v=pay(best);u=pay(pu)
    assert u>=v and (u==v)==(r==1 or c==h*(r-1))
    return a+b,pu,best,u,v

def base(edges,required,m):
    # At most two branches per step. Bounds come solely from output cardinality m.
    out=set()
    def visit(x):
        if len(x)>m:return
        e=next((a for a in edges if not x&a),None)
        if e is None:
            if len(x)<m:raise AssertionError('incumbent not optimal')
            out.add(frozenset(x));return
        for i in e:visit(x|{i})
    visit(required)
    return out

def go():
    groups=defaultdict(Counter)
    records=[];hashes={}
    for name in ['045','050']:
        src=R/('QARC-NEXT-'+name)
        data=R/'QARC-NEXT-051'/(name+'-marginal.csv')
        hashes[name]=[digest(p) for p in [src/'graphs.json',src/'contracts.gz',data]]
        with data.open(encoding='utf8') as f:
            D={(int(r['index']),int(r['k']),int(r['b'])):r for r in csv.DictReader(f)}
        g=json.loads((src/'graphs.json').read_bytes())
        closure={d:paths(len(a),e) for d,(a,e) in g.items()}
        for i,v in enumerate(map(json.loads,gzip.open(src/'contracts.gz'))):
            axis=g[v['axis']][0];s=v['s']
            rank=sorted(range(len(s)),key=lambda j:(-s[j],axis[j]))
            G=[({x,y},s[y]-s[x]-eps*h) for x,y,h in closure[v['axis']] if s[y]-s[x]>eps*h]
            assert all(x<=2*t for e,x in G)
            for k in [5,8,16,32]:
                q=set(rank[:k])
                M=set().union(*(e&q for e,x in G if x>t and len(e&q)==1))
                if any(not e<=M for e,x in G if e<=q and x>t):continue
                m=int(D[i,k,0]['r'])
                if int(D[i,k,0]['upper'])<2:continue
                covers=base([e for e,x in G if e<=q],M,m)
                assert len(covers)==int(D[i,k,0]['upper'])
                core=frozenset.intersection(*covers)
                if len(core)!=m-1:continue
                tips=frozenset.union(*covers)-core
                h=len(tips);c=len(core)
                assert h==len(covers)
                for b in range(4):
                    row=D[i,k,b]
                    assert row['key']==v['key'] and int(row['r'])==max(0,m-b)
                    r=int(row['r'])
                    size,pu,p,u,z=optimum(c,h,r)
                    assert int(row['upper'])==int(row['lower'])==size
                    assert abs(float(row['minimax_norm'])-float(z/k))<1e-7
                    assert abs(float(row['uniform_norm'])-float(u/k))<1e-7
                    assert int(row['improve'])==(u>z)
                    for gr in ['ALL',v['group']]:
                        groups[gr,k,b].update(covered=1,improved=int(u>z),
                            avoid_tips=int(u>z and p==0),balance=int(u>z and p>0))
                    records.append(dict(source=name,index=i,k=k,b=b,core=sorted(core),tips=sorted(tips),
                        pu=str(pu),p=str(p),uniform=str(u/k),value=str(z/k)))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,['group','k','b',*next(iter(groups.values()))],lineterminator='\n');w.writeheader()
    for (g,k,b),x in sorted(groups.items()):w.writerow(dict(group=g,k=k,b=b,**x))
    p=H/'orbits.csv';h=H/'orbits.json.gz'
    payload=dict(inputs=hashes,cells=records)
    if '--check' in sys.argv:
        assert p.read_text(encoding='utf8')==buf.getvalue() and json.load(gzip.open(h))==payload
    else:
        p.write_bytes(buf.getvalue().encode())
        with gzip.GzipFile(str(h),'wb',mtime=0) as out:out.write(json.dumps(payload,separators=(',',':')).encode())
    print('PASS',sum((v for (g,k,b),v in groups.items() if g=='ALL'),Counter()))
if __name__=='__main__':go()
