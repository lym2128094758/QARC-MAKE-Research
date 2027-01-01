"""Lexicographic ternary frontier pricing and exact a posteriori game bounds."""
from fractions import Fraction as F
from math import lcm
from graphlib import TopologicalSorter
from pathlib import Path
import json,gzip,csv,sys,time,itertools,os,platform
import numpy as np
from scipy.optimize import linprog
import psutil
H=Path(__file__).resolve().parent
S=25<<40
def closure(n,edges):
    par=[[] for _ in range(n)]
    for a,b in edges:par[b].append(a)
    via=[{} for _ in range(n)]
    for b in TopologicalSorter(dict(enumerate(par))).static_order():
        for a in par[b]:
            via[b][a]=1
            for i,d in via[a].items():via[b][i]=min(via[b].get(i,n),d+1)
    return [(a,b,d) for b,z in enumerate(via) for a,d in z.items()]
def compile_roles(s,q,paths,eps=S//10,tau=S//5):
    idx={u:i for i,u in enumerate(q)}
    if len(idx)!=len(q) or min(s)<0 or max(s)>S or not q or min(q)<0 or max(q)>=len(s) or min(eps,tau)<0:raise ValueError('domain')
    unary=0;weak=[0]*len(q);strong=[0]*len(q)
    for a,b,d in paths:
        g=s[b]-s[a]-d*eps
        if g<=0:continue
        if g>2*tau:raise ValueError('background outside certified regime')
        i=idx.get(a);j=idx.get(b)
        if i is None or j is None:
            if g>tau and (i is not None or j is not None):unary|=1<<(j if i is None else i)
            continue
        weak[i]|=1<<j;weak[j]|=1<<i
        if g>tau:strong[i]|=1<<j;strong[j]|=1<<i
    return unary,tuple(weak),tuple(strong)
class Frontier:
    def __init__(self,c,b,limit=1000000):
        force,e,h=c;self.k=k=len(e);self.b=b;self.width=0;self.peak=1
        if not 0<=b<=k:raise ValueError('budget')
        # Last-use mask forgets all old vertices with no unprocessed neighbors.
        graph=[];D=[(0,0,0)]
        for i in range(k):
            a=1<<i;alive=0
            for z in e[i+1:]:alive|=z
            alive&=(a<<1)-1
            self.width=max(self.width,alive.bit_count())
            ids={};arcs=[]
            for u,(ed,keep,withdraw) in enumerate(D):
                def add(t,f,w,r,x):
                    v=ids.setdefault((t,f&alive,w&alive),len(ids));arcs.append((u,v,r,x))
                if not (force&a or e[i]&keep or h[i]&withdraw):add(ed,keep|a,withdraw,0,0)
                if not h[i]&keep:add(ed,keep,withdraw|a,a,0)
                if ed<b:add(ed+1,keep,withdraw,0,a)
            D=list(ids);self.peak=max(self.peak,len(D))
            if len(D)>limit:raise OverflowError('state cap')
            graph.append((len(D),arcs))
        self.graph=graph
    def price(self,w):
        vals=[(0,0,0,0)]
        for i,(n,arcs) in enumerate(self.graph):
            nxt=[None]*n
            for u,v,r,x in arcs:
                c,z,m,t=vals[u]
                y=(c+bool(r),z+(w[i] if r else 0),m|r,t|x)
                if nxt[v] is None or y<nxt[v]:nxt[v]=y
            vals=nxt
        return min(vals)
def rational(x):
    v=[F(float(y)).limit_denominator(10**7) for y in x]
    if min(v)<0 or sum(v)!=1:raise ArithmeticError('rational reconstruction')
    return v
def best(d,pool,w,sgn):
    L=lcm(*(f.denominator for f in w))
    v=[sum(int(x*L) for x,a in zip(w,pool) if a>>i&1) for i in range(d.k)]
    r,z,m,t=d.price([sgn*x for x in v])
    return F(2*(r*L-sgn*z),d.k*L),m,t
def solve(d,maxsteps=1000):
    r,_,init,_=d.price([0]*d.k);pool=[init];history=[]
    for step in range(maxsteps):
        n=len(pool)
        if n==1:p=q=[F(1)]
        else:
            A=np.array([[(a^b).bit_count() for b in pool] for a in pool],float)
            res=linprog([0]*n+[1],A_ub=np.c_[A,-np.ones(n)],b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1])
            if not res.success:raise ArithmeticError(res.message)
            p=rational(res.x[:-1]);q=rational(-res.ineqlin.marginals)
        upper,j,ej=best(d,pool,p,1);lower,i,ei=best(d,pool,q,-1)
        if lower>upper:raise AssertionError('invalid bounds')
        history.append([str(lower),str(upper),i,j])
        if lower==upper or step+1==maxsteps:
            return dict(r=r,pool=pool,p=list(map(str,p)),q=list(map(str,q)),bounds=history,
                        width=d.width,peak_states=d.peak,exact=lower==upper)
        new=sorted({i,j}-set(pool))
        if not new:raise ArithmeticError('restricted fractions did not close')
        pool.extend(new)
def read():
    for stage in ('045','050'):
        home=H.parent/('QARC-NEXT-'+stage)
        axes=json.loads((home/'graphs.json').read_bytes())
        cache={}
        with gzip.open(home/'contracts.gz') as f:
            for i,line in enumerate(f):
                x=json.loads(line);s=x['s'];ax=x['axis'];ids,edges=axes[ax]
                if ax not in cache:cache[ax]=closure(len(ids),edges)
                order=sorted(range(len(s)),key=lambda j:(-s[j],ids[j]))
                yield stage+'-'+str(i),x,order,edges,cache[ax]
def main():
    out=H/'certificates.jsonl.gz';proc=psutil.Process();start=time.monotonic()
    cache={};written=0
    wz=out.with_suffix('.partial')
    with gzip.GzipFile(str(wz),'wb',mtime=0) as f:
        for ref,x,order,edges,paths in read():
            for k in (5,6):
                t=time.perf_counter();c=compile_roles(x['s'],order[:k],paths)
                prep=time.perf_counter()-t
                for b in range(4):
                    key=c,b;reuse=key in cache
                    t=time.perf_counter()
                    if not reuse:cache[key]=solve(Frontier(c,b))
                    result=cache[key];end=time.perf_counter()
                    rec=dict(ref=ref,k=k,b=b,compiled=c,cache_hit=reuse,prep_s=prep,game_s=end-t,**result)
                    f.write(json.dumps(rec,separators=(',',':')).encode()+b'\n');written+=1
            if written%400==0:
                print('heartbeat',written,len(cache),round(time.monotonic()-start,2),proc.memory_info().rss,flush=True)
    assert written==7536
    os.replace(wz,out)
    print('DONE',written,len(cache),round(time.monotonic()-start,3),getattr(proc.memory_info(),'peak_wset',proc.memory_info().rss),platform.python_version())
if __name__=='__main__':main()
