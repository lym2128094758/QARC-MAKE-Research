"""Calibrated coordinate diagnostics, no private assets."""
from pathlib import Path
import gzip,sys,json,math,platform,hashlib
from decimal import Decimal as D,getcontext,ROUND_HALF_EVEN
import numpy as np,scipy
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parent
def load(st,f):return json.loads((R/('QARC-NEXT-'+st)/f).read_bytes())
getcontext().prec=80
common={x['model']:x['calibration'] for x in load('010','evidence/visual-run-index.json')['runs'] if x['dataset']=='common'}
c=load('007B','evidence/vit-fit-parameters.json');v=load('006','evidence/vit-parameters.json')['parameters']['standardized'];a=load('038','contrast.json')
Z=np.load(H/'contract-inputs.npz',allow_pickle=False);S=2**40
print(platform.python_version(),np.__version__,scipy.__version__)
def h(x):return hashlib.sha256(x.tobytes()).hexdigest()
n=0;coords=0;count=0;changed=0
for j,g in enumerate(load('076','manifest.json')['groups']):
 st,split,ax,m=(g[k] for k in ('stage','split','axis','model'))
 rows=[(i,r) for i,r in enumerate(map(json.loads,gzip.open(R/('QARC-NEXT-'+st)/'contracts.gz'))) if (r['group'] if st=='045' else 'all',r['axis'],r['model'])==(split,ax,m)]
 xx=Z['x'+str(j)];fold=Z['f'+str(j)];assert len(xx)==len(fold)==len(rows)==g['rows']
 data=[];ys=[];ints=[]
 for (i,r),x,f in zip(rows,xx,fold):
  if ax=='common':
   z=common[m]['calibration'][int(f)];mu,sd=z['mu'],z['sigma']
  elif ax=='coco':mu,sd=c['center'],c['scale']
  elif split=='historic':mu,sd=v['center'],v['scale']
  else:mu,sd=a['mu'],a['sigma']
  t=(x.astype(float)-mu)/sd;u=expit(t);pred=np.rint(u*S).astype(np.int64)*25
  data.append(t);ys.append(u);ints.append(pred);n+=1;coords+=len(t)
  alt=pred.copy()
  for b in np.flatnonzero((pred!=r['s']) | (abs((u*S)%1-.5)<.002)):
   q=float(t[b]);true=D(S)/(1+(-D(q)).exp());expected=int(true.to_integral_value(rounding=ROUND_HALF_EVEN))*25
   alt[b]=expected
   if pred[b]!=r['s'][b] or expected!=pred[b] or (st=='045' and i==404 and b==57):
    print('edge',st,i,int(b),q.hex(),float(u[b]).hex(),(1/(1+math.exp(-q))).hex(),float(u[b])*S,str(true)[:32],int(pred[b]),r['s'][b],expected)
   if pred[b]!=r['s'][b]:
    count+=1
    sys.path.insert(0,str(R/'QARC-NEXT-075'));import replay
    ids,e=load(st,'graphs.json')[ax];edges=replay.edge_order(len(ids),e)
    for k in (5,6):
     def act(s):
      order=sorted(range(len(s)),key=lambda j:(-s[j],ids[j]))[:k];w,_=replay.raw(s,order,edges)
      return order,{a:b[0] for a,b in w.items()},[replay.minimizers(w,j) for j in range(4)]
     assert act(pred.tolist())==act(r['s']);print('same_actions',k,act(r['s'])[2])
  if not np.array_equal(alt,r['s']):
   sys.path.insert(0,str(R/'QARC-NEXT-075'));import replay
   ids,e=load(st,'graphs.json')[ax];edges=replay.edge_order(len(ids),e);changed+=1
   for k in (5,6):
    def witness(s):
     ix=sorted(range(len(s)),key=lambda t:(-s[t],ids[t]))[:k];w,_=replay.raw(s,ix,edges)
     return ix,{a:b[0] for a,b in w.items()},[replay.minimizers(w,b) for b in range(4)]
    assert witness(alt.tolist())==witness(r['s'])
 print(j,h(np.array(data)),h(np.array(ys)),h(np.array(ints)))
assert n==942
print('total',n,coords,'different',count,'near_decimal_changed_vectors',changed)

