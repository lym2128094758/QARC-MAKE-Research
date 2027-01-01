"""Rebuild via upward interval propagation over the original edges and compare 092 risks."""
from pathlib import Path
import sys,csv,json,gzip,io,functools,collections,hashlib
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent;R=H.parent
sys.path[:0]=[str(R/'QARC-NEXT-075'),str(R/'QARC-NEXT-092')]
from replay import raw,edge_order,minimizers
from study import loss,lp,solve,policy,canonical
S=25*2**40;T=S//5
def save(n,data):
 p=H/n;b=data.encode()
 if p.exists() or '--check' in sys.argv:assert p.read_bytes().replace(b'\r\n',b'\n')==b
 else:p.write_bytes(b)
@functools.cache
def noise(A,k):
 L=loss(A,k)/k
 base=lp(L,len(A),1)[0]
 vals=[[solve(L,i,e)[0] for i in range(k)] for e in [0,.1,.25]]
 v=vals[1];hidden=policy(L,.1,range(k),'hidden')[0];uni=policy(L,.1,range(k),'uniform')[0]
 canon,order=canonical(A,k);n=len(order)
 reduced=policy(loss(canon,n),.1,range(n),'uniform')[0]*n/k**2+(k-n)*base/k
 # Direct normal form, all private choices of index + action pair.
 G=np.column_stack([((np.where((np.arange(1<<k)>>i)&1,.1,.9))[:,None,None]*L[:,:,None]+(np.where((np.arange(1<<k)>>i)&1,.9,.1))[:,None,None]*L[:,None,:]).reshape(1<<k,-1) for i in range(k)])
 for expected,ng,p in [(hidden,1,1),(uni,k,1/k)]:
  sol,x,y=lp(G,G.shape[1]//ng,ng,[p]*ng)
  assert abs(sol-expected)<1e-8 and abs(np.max(G@x)-sol)<1e-8 and abs(np.sum(np.min((y@G).reshape(ng,-1),axis=1))*p-sol)<1e-8
 return base,vals,hidden,uni,reduced
def main():
 for domain in ['visual','audio']:
  z=json.load(gzip.open(H/(domain+'.json.gz')));ax=z['axis'];edges=edge_order(len(ax),z['edges'])
  rows={(int(r['rank']),int(r['k']),int(r['b'])):r for r in csv.DictReader((H/(domain+'-rows.csv')).open())}
  stat=collections.Counter();table=[]
  for item in z['rows']:
   s=item['s'];idx=item['rank'];lo=[max(0,x-T) for x in s]
   for a,b in edges:lo[a]=max(lo[a],lo[b]-S//10)
   if any(l>u+T for l,u in zip(lo,s)):
    assert (idx,5,0) not in rows;continue
   stat['D']+=1
   for k in [4,5,6]:
    q=sorted(range(len(s)),key=lambda j:(-s[j],ax[j]))[:k]
    # Original-edge extension. With all fixed feasible, no budget can improve on R=empty.
    lower=[s[j] if j in q else max(0,s[j]-T) for j in range(len(s))]
    for a,b in edges:lower[a]=max(lower[a],lower[b]-S//10)
    fixed=all(l<=(s[j] if j in q else s[j]+T) for j,l in enumerate(lower))
    if not fixed:w,_=raw(s,q,edges)
    if k==4:
     stat['K4']+=not fixed and minimizers(w,1)!=(0,);continue
    for b in range(4):
     r=rows.pop((idx,k,b));A=tuple(map(int,r['actions'].split('.')))
     assert A==((0,) if fixed else minimizers(w,b))
     stat['conditions']+=1
     if len(A)==1:continue
     base,vals,hidden,uni,reduced=noise(A,k);v=vals[1];best=min(v)
     assert abs(base-float(r['R_opt']))<1e-8 and abs(base-min(vals[0])-float(r['best_gain0']))<1e-8 and abs(base-min(vals[2])-float(r['best_gain25']))<1e-8
     stat['multi']+=1;stat['hidden_better']+=int(hidden<best-1e-8);stat['reduced_mismatch']+=int(abs(uni-reduced)>1e-8)
     table.append(dict(rank=idx,k=k,b=b,m=len(A),base=base,best_public=best,random_public=sum(v)/k,random_hidden=uni,optimal_hidden=hidden,uniform_reduced=reduced,positions='.'.join(str(i) for i,u in enumerate(v) if abs(u-best)<1e-8)))
  assert not rows
  saved=json.loads((H/(domain+'-summary.json')).read_bytes())
  assert all(saved[key]==stat[key] for key in ('D','K4','conditions')) and stat['multi']==saved['multiple']
  for r in table:
   for v in r:
    if isinstance(r[v],float):r[v]=round(r[v],10)
  out=io.StringIO();w=csv.DictWriter(out,list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table);save(domain+'-eta10.csv',out.getvalue())
  for v in ['base','best_public','random_public','random_hidden','optimal_hidden']:
   stat[v]=round(sum(x[v] for x in table)/len(table),10)
  print(domain,dict(stat),flush=True)
if __name__=='__main__':main()
