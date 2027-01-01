"""Finite-horizon, hidden randomized behavioral strategies. Independent backward best-response certificate."""
from pathlib import Path
import sys,json,time,csv,itertools,collections
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R/'QARC-NEXT-089'))
from noise import loss
def solve(A,n,k,eta=.1,c=.01,adaptive=True,fixed=None,depth=2):
 L=loss(A,n)/k;T,m=L.shape
 weight=lambda i,t:np.where((np.arange(T)>>i)&1==t,1-eta,eta)
 # Fully specified leaf blocks use realization mass, equality of incoming/outgoing mass for each observation.
 M=[];eq=[];rhs=[];leaves=[];nodes={}
 def block(history,w,cost):
  h=len(M);M.extend((w[:,None]*(L+cost)).T);leaves.append((history,h))
  return list(range(h,h+m))
 def node(history,w,avail):
  options=[];nodes[history]=options
  if fixed is None or not avail:options.append(block(history,w,len(history)*c))
  if len(history)<depth:
   for i in avail:
    if fixed is not None and i!=avail[0]:continue
    arms=[node(history+((i,b),),w*weight(i,b),[j for j in avail if j!=i]) for b in [0,1]]
    eq.append((arms[0],arms[1]));rhs.append(0);options.append(arms[0])
  return sum(options,[])
 if adaptive or fixed is not None:
  root=node((),np.ones(T),list(range(n)) if fixed is None else list(fixed))
 else:
  root=block((),np.ones(T),0)
  for l in range(1,depth+1):
   for ix in itertools.combinations(range(n),l):
    branches=[]
    for bits in itertools.product(range(2),repeat=l):
     hist=tuple(zip(ix,bits));branches.append(block(hist,np.prod([weight(i,b) for i,b in hist],axis=0),c*l))
    root+=branches[0]
    for br in branches[1:]:eq.append((branches[0],br));rhs.append(0)
 eq.append((root,[]));rhs.append(1)
 rows=[];cols=[];data=[]
 for i,(left,right) in enumerate(eq):
  for s,b in [(1,left),(-1,right)]:
   rows.extend([i]*len(b));cols.extend(b);data.extend([s]*len(b))
 z=linprog([0.]*len(M)+[1],np.c_[np.array(M).T,-np.ones(T)],np.zeros(T),coo_matrix((data,(rows,cols)),shape=(len(eq),len(M)+1)).tocsr(),rhs,options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
 assert z.success
 q=-z.ineqlin.marginals
 assert abs(sum(q)-1)<1e-7 and min(q)>-1e-8
 def br(w,avail,h):
  stop=float(min(w@L))
  if not avail or h==0:return stop
  choices=[c*sum(w)+sum(br(w*weight(i,b),[j for j in avail if j!=i],h-1) for b in (0,1)) for i in (avail[:1] if fixed is not None else avail)]
  return min(choices) if fixed is not None else min(stop,*choices)
 if adaptive or fixed is not None:lower=br(q,list(fixed) if fixed is not None else list(range(n)),depth)
 else:lower=min([float(min(q@L))]+[br(q,list(ix),l) if False else c*l+sum(min((q*np.prod([weight(i,b) for i,b in zip(ix,bits)],axis=0))@L) for bits in itertools.product(range(2),repeat=l)) for l in range(1,depth+1) for ix in itertools.combinations(range(n),l)])
 upper=max(z.x[:-1]@np.array(M));assert abs(upper-lower)<1e-7,(upper,lower)
 return dict(value=z.fun,lower=float(lower),upper=float(upper),prior={int(t):float(q[t]) for t in np.flatnonzero(q>1e-12)},leaves=[[hist,{int(i):float(a) for i,a in enumerate(z.x[j:j+m]) if a>1e-12}] for hist,j in leaves if sum(z.x[j:j+m])>1e-12])
def main():
 start=time.perf_counter();result=[];cert={}
 z=list(csv.DictReader((R/'QARC-NEXT-092/conditions.csv').open()))
 for (cid,k),r in sorted({(r['structure'],int(r['k'])):r for r in z if int(r['m'])>1}.items()):
  A=list(map(int,cid.split('.')));n=max(A).bit_length()
  for e,c in [(.1,0),(.1,.01),(.25,.01),(.1,.05)]:
   d={'adaptive':solve(A,n,k,e,c),'batch':solve(A,n,k,e,c,False),'one':solve(A,n,k,e,c,depth=1)}
   v={name:x['value'] for name,x in d.items()};assert v['adaptive']<=v['batch']+1e-7<=v['one']+2e-7
   cert[f'{cid}/{k}/{e}/{c}']=d
   result.append(dict(structure=cid,k=k,e=e,c=c,**v,adaptive_gain=v['batch']-v['adaptive'],extra_gain=v['one']-v['adaptive']))
 with (D/'decisions.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,result[0].keys(),lineterminator='\n');w.writeheader();w.writerows(result)
 (D/'cert.json').write_text(json.dumps(cert,separators=(',',':')))
 for e,c in sorted({(x['e'],x['c']) for x in result}):
  g=[x for x in result if (x['e'],x['c'])==(e,c)];print(e,c,len(g),sum(x['adaptive_gain']>1e-7 for x in g),sum(x['extra_gain']>1e-7 for x in g),max(g,key=lambda x:x['adaptive_gain']))
 print('seconds',time.perf_counter()-start)
if __name__=='__main__':main()
