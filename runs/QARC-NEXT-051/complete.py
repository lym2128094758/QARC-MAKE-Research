"""Exact enumeration via optimal projected layers, kill duplicate R by mask, audit small family games."""
from pathlib import Path
import sys,math,time,functools
W=Path(__file__).resolve().parent
for n in ['045','046']:sys.path.insert(0,str(W.parent/('QARC-NEXT-'+n)))
from engine import *
from projection import solve as project
from scipy.optimize import linprog
def family(F,limit=10000):
 if F.r is None:return [],0
 if F.r==0:return [0],1
 out=set()
 def visit(A,left,fixed):
  if left==0:
   yield fixed;return
  if len(A)<left or F.width(A)<left:return
  if len(A)==left:yield fixed|A;return
  i=min(A);B=A-{i}
  yield from visit(B-F.near[i],left-1,fixed|{i})
  yield from visit(B,left,fixed)
 for free,A in F.layers:
  for fixed in visit(A,F.width(A),set()):
   out.add(sum(1<<i for i in F.Q-free-fixed))
   if len(out)>=limit:return sorted(out),F.upper
 return sorted(out),len(out)
@functools.lru_cache(None)
def game(masks):
 D=np.array([[(i^j).bit_count() for j in masks] for i in masks],float)
 n=len(D);unif=D.mean(0).max()
 if n==1 or np.all(D.sum(0)==D.sum(0)[0]):return float(unif),float(unif)
 res=linprog([0]*n+[1],A_ub=np.c_[D,-np.ones(n)],b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1],bounds=(0,None))
 assert res.success and np.max(D@res.x[:-1])-res.fun<1e-7 and np.min(-res.ineqlin.marginals@D)>=res.fun-1e-7
 return float(unif),float(res.fun)
def main():
 source=sys.argv[1];src=R/('QARC-NEXT-'+source);g=load(src/'graphs.json');ps={k:paths(*v)[0] for k,v in g.items()}
 t=time.time();allrows=[];fail=[];counts=collections.Counter()
 for ix,z in enumerate(read(src/'contracts.gz')):
  s=np.array(z['s']);ax=g[z['axis']][0];top=np.lexsort((np.argsort(np.argsort(ax)),-s)).tolist()
  a,c,h=ps[z['axis']];gap=s[c]-s[a]-h*E
  for k in [5,8,16,32]:
   q=top[:k];idx={u:j for j,u in enumerate(q)}
   gaps=[(idx.get(int(a[l]),-int(a[l])-1),idx.get(int(c[l]),-int(c[l])-1),int(gap[l])) for l in np.flatnonzero(gap>0)]
   for b in range(4):
    F=project(range(k),gaps,T,b);opts,upper=family(F);n=len(opts)
    if k<=8:assert {sum(1<<v for v in r) for r in F.enumerate_small()}==set(opts)
    assert n and all(x.bit_count()==F.r for x in opts)
    vals=game(tuple(opts)) if n==upper and n<=1024 else [None,None]
    flag=vals[0]!=None and vals[0]-vals[1]>1e-7
    row=dict(index=ix,key=z['key'],axis=z['axis'],model=z['model'],k=k,b=b,r=F.r,lower=n,upper=upper,uniform=vals[0],minimax=vals[1],strict=int(flag))
    allrows.append(row);counts[k,n==upper,vals[0]!=None,bool(flag)]+=1
    if flag:fail.append(dict(**row,opt=opts,q=q))
  if ix%50==0:print(ix,len(allrows),len(fail),time.time()-t,flush=True)
 write(W/(source+'-complete.csv'),allrows);gz(W/(source+'-complete.gz'),fail);print(counts,time.time()-t)
if __name__=='__main__':main()
