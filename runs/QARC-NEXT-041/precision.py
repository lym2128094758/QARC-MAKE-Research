"""Second implementation of SONYC ridge predictions across device and dtype."""
import torch,sys,numpy as np,json,time
from pathlib import Path
H=Path(sys.argv[1])/'runs/QARC-NEXT-037'
z=np.load(H/'features.npz');raw=z['X'];train=z['train'];ref=np.load(H/'raw_validation_scores.npy')
doc=json.loads((H/'cohort.json').read_bytes());ax=doc['axis'];edges=[(ax.index(a),ax.index(b)) for a,b in doc['edges']]
def classify(s):
 p=np.clip(s,0,1);q=np.argsort(-p,axis=1,kind='stable')[:,:4]
 def check(row,u,t):
  def possible(shown,free):
   return all((0 if b==free else row[b]-(0 if b in shown else t))<=(1 if a==free else row[a]+(0 if a in shown else t))+.1+1e-12 for a,b in edges)
  d=all(possible([v],v) for v in u);return d,d and not any(possible(u,v) for v in u)
 return q.tolist(),[[check(r,i,t) for r,i in zip(p,q)] for t in [.15,.20,.30]]
out=[];qr,rr=classify(ref)
for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
 for dtype in [torch.float32,torch.float64]:
  for th in ([1,4] if device=='cpu' else [1]):
   torch.set_num_threads(th);start=time.monotonic()
   a=torch.tensor(raw,dtype=dtype,device=device);x=(a-a[train].mean(0))/a[train].std(0,correction=0).clamp_min(1e-12)
   x=torch.cat([x,torch.ones((len(x),1),dtype=dtype,device=device)],1)
   reg=torch.eye(x.shape[1],dtype=dtype,device=device);reg[-1,-1]=0
   cols=[]
   for y in z['y'].T:
    ix=train&np.isfinite(y);t=x[ix]
    coef=torch.linalg.solve(t.T@t+reg,t.T@torch.tensor(y[ix],dtype=dtype,device=device))
    cols.append((x[~train]@coef).cpu().numpy())
   b=np.stack(cols,1);q,r=classify(b)
   out.append(dict(device=device,dtype=str(dtype),threads=th,max_abs=float(abs(b-ref).max()),order_diffs=sum(a!=b for a,b in zip(q,qr)),status_diffs=sum(a!=b for w,u in zip(r,rr) for a,b in zip(w,u)),seconds=time.monotonic()-start))
print(json.dumps(out))
