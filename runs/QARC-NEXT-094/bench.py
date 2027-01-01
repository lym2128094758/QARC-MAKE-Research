"""One CPU process, three replicates, no hardware-isolated memory claim."""
from pathlib import Path
import sys,time,json,csv,random,statistics,psutil,itertools,collections,math,os,gzip
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent;R=H.parent
for n in [46,51,72,75,88]:sys.path.insert(0,str(R/f'QARC-NEXT-{n:03d}'))
import frontier_game as fg
import replay
from pricing import play,build
from capacity import formula
from compact import compact
from implicit import pair
import networkx as nx
P=psutil.Process();clock=time.perf_counter
def measure(name,case,k,b,m,rep,prep,run,check):
    t=clock();data=prep();a=clock();sol=run(data);v=clock();value,active,cols,gap=check(data,sol);end=clock()
    assert gap<1e-8,(name,case,gap)
    if rep>=0:
        writer.writerow([name,case,k,b,m,rep,a-t,v-a,end-v,end-t,getattr(P.memory_info(),'peak_wset',P.memory_info().rss),value,active,cols,gap]);file.flush()
def distance(A):
    mat=np.array([[(i^j).bit_count() for i in A] for j in A],float);m=len(A)
    x=linprog([0]*m+[1],A_ub=np.c_[mat,-np.ones(m)],b_ub=np.zeros(m),A_eq=[[1]*m+[0]],b_eq=[1])
    assert x.success
    return x.fun,sum(x.x[:-1]>1e-9)
def run(case,s,q,e,b,m,answer,rep,disjoint=False):
    k=len(q);paths=fg.closure(len(s),e)
    def do(name,prep,fn,chk):measure(name,case,k,b,m,rep,prep,fn,chk)
    def new():
        return fg.Frontier(fg.compile_roles(s,q,paths),b)
    def verify(d,z):
        a=z['pool'];p=[F(x) for x in z['p']];r=[F(x) for x in z['q']]
        hi=fg.best(d,a,p,1)[0];lo=fg.best(d,a,r,-1)[0]
        assert hi==lo==answer
        return str(hi),sum(x>0 for x in p),len(a),0
    do('dp',new,fg.solve,verify)
    if k<=32:
        do('old-oracle',lambda:build(s,q,{(i,j):d for i,j,d in paths},b)[0],lambda a:play(a,k),
           lambda d,z:(z['upper'],sum(x>1e-9 for x in z['primal']),z['pool'],max(abs(z[t]-float(answer)) for t in ('upper','lower'))))
    if disjoint:
        if k<=32:
            formula.cache_clear()
            do('capacity',lambda:((2,1),)*(k//2),lambda g:formula(g,k//2-b),lambda g,z:(str(z[-1]/k),'',k//2,float(abs(z[-1]/k-answer))))
        if b==0:
            do('poles',lambda:nx.Graph(e),pair,lambda g,z:(z[-1]/k,2,2,abs(z[-1]/k-float(answer))))
    if k<=8:
        def raw():return replay.raw(s,q,replay.edge_order(len(s),e))[0]
        def masks(w):return replay.minimizers(w,b)
        def score(a):
            replay.semantic.cache_clear()
            return replay.semantic(a,k)
        do('truth-enum',lambda:masks(raw()),score,lambda a,z:(z['opt'],sum(F(x)>0 for x in z['p']),len(a),abs(float(F(z['opt'])-answer))))
        do('distance',lambda:masks(raw()),distance,lambda a,z:(z[0]/k,z[1],len(a),abs(z[0]/k-float(answer))))
        compact.cache_clear()
        do('marginal',lambda:masks(raw()),lambda a:compact(a,k),lambda a,z:(z[1]/k,sum(x>1e-9 for x in z[2]),len(a),abs(z[1]/k-float(answer))))
def main():
    z=list(csv.DictReader((R/'QARC-NEXT-075/rows.csv').open()))
    target=[max((r for r in z if int(r['k'])==k and int(r['b'])==b),key=lambda x:int(x['m'])) for k in (5,6) for b in range(4)]
    target.extend(r for r in z if r['ref']=='050-96' and r['k']=='6')
    seen=set()
    for ref,x,q,e,p in fg.read():
        for r in target:
            if r['ref']!=ref:continue
            k,b=int(r['k']),int(r['b']);key=(ref,k,b)
            if key in seen:continue
            seen.add(key)
            for rep in [-1,0,1,2]:run(ref,x['s'],q[:k],e,b,int(r['m']),F(r['optimal']),rep)
    print('real',len(seen),flush=True)
    for h in [2,4,8,16,32,64]:
        k=h*2;e=[(2*i,2*i+1) for i in range(h)]
        for b in (0,h//2):
            r=h-b;m=math.comb(h,r)*(1<<r);value=F(2*r*(k-r),k*k)
            for rep in [-1,0,1,2]:run('disjoint', [0,15*fg.S//100]*h,list(range(k)),e,b,m,value,rep,True)
        print('pairs',h,flush=True)
    # Ordering ablation: same matching, two linear orders.
    for h in (3,5,7,9):
        n=2*h
        for order in ('paired','split'):
            e=[(i,i+h) for i in range(h)] if order=='split' else [(i*2,i*2+1) for i in range(h)]
            s=[0]*n
            for a,z in e:s[z]=15*fg.S//100
            d=fg.Frontier(fg.compile_roles(s,list(range(n)),fg.closure(n,e)),1)
            print('order',h,order,d.width,d.peak,d.price([1]*n)[0],flush=True)
    try:fg.compile_roles([0,fg.S],[0,1],[(0,1,1)])
    except ValueError:print('PASS rejected all-background violation')
    else:raise AssertionError()
    print('PASS')
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    with (H/'bench.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow('method case k b m rep prep_s solve_s check_s total_s cumulative_process_peak_bytes risk support columns error'.split())
        main()
