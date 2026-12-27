"""D and B. Exact conditional expected micro F1 for a single uniform-order draw per image.
The support can be random. NA if no draw yields both truth signs. Keep the probability of estimability.
"""
from pathlib import Path
import sys,itertools,gzip,json,collections
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from metrics import D,S,put,common,quality
def contributions(r,ks):
 b=common(r,ks);out=collections.Counter()
 for m in r['withdrawals']['uniform24']:
  pos=[i for i in range(4) if b>>i&1 and not m>>i&1 and r['y'][i]>=0]
  p=sum(r['y'][j] for j in pos)
  flags=int(p>0)+2*int(len(pos)>p)
  values=[]
  for a in [r['withdrawals'][ks[0]][0],m]:
   x=r['display'][str(a)];called=[j for j in pos if x[j]>=S//2]
   values.extend([p+len(called),2*sum(r['y'][j] for j in called)])
  out[flags,*values]+=1
 return out
def solve(dec,idx):
 prob=np.zeros((4,1));prob[0,0]=1;num=np.zeros_like(prob)
 for hist in dec:
  if len(hist)==1 and next(iter(hist))==(0,0,0,0,0):continue
  width=prob.shape[1];zz=np.zeros((4,width+max(z[idx] for z in hist)));tt=np.zeros_like(zz)
  for z,c in hist.items():
   v=z[0];d=z[idx];a=z[idx+1];w=c/24
   for j in range(4):
    zz[j|v,d:d+width]+=w*prob[j]
    tt[j|v,d:d+width]+=w*(num[j]+a*prob[j])
  prob,num=zz,tt
 assert abs(prob.sum()-1)<1e-10
 s=prob[3].sum();assert prob[3,0]==0
 return s,float(np.sum(num[3,1:]/np.arange(1,num.shape[1]))/s) if s>0 else 'NA'
def brute(dec):
 vals=[0,0,0]
 for combo in itertools.product(*(list(v.items()) for v in dec)):
  flags=0;p=1;counts=[0]*4
  for z,n in combo:
   flags|=z[0];p*=n/24
   for j in range(4):counts[j]+=z[j+1]
  if flags==3:
   vals[0]+=p;vals[1]+=p*counts[1]/counts[0];vals[2]+=p*counts[3]/counts[2]
 return [vals[0],*[x/vals[0] if vals[0] else 'NA' for x in vals[1:]]]
def run():
 groups=collections.defaultdict(list)
 for r in map(json.loads,gzip.open(H/'trace.jsonl.gz')):groups[r['cell']].append(r)
 out=[];emp=[];tests=0
 for cell,g in sorted(groups.items()):
  for ks in [D,*[(k,) for k in D]]:
   dec=[contributions(r,ks) for r in g];p,ft=solve(dec,1);q,fr=solve(dec,3);assert abs(p-q)<1e-10
   chosen=sorted(dec,key=lambda z:-max(t[0] for t in z))[:5]
   exp=brute(chosen);px,ff=solve(chosen,1);_,rr=solve(chosen,3)
   assert all(v==u or abs(v-u)<1e-10 for u,v in zip(exp,[px,ff,rr]));tests+=1
   out.append(dict(cell=cell,mask='+'.join(ks),deterministic=ks[0],n=len(g),probability_both_signs=p,conditional_f1_deterministic=ft,conditional_f1_one_draw=fr,conditional_random_minus_deterministic=fr-ft if p else 'NA'))
   for draw in range(50):
    arrays=[[],[]]
    for r in g:
     m=r['withdrawals']['random50'][draw];b=common(r,ks)&~m
     for j,k in enumerate([r['withdrawals'][ks[0]][0],m]):
      for i in range(4):
       if b>>i&1:arrays[j].append((r['key'],r['names'][i],r['y'][i],r['display'][str(k)][i],1))
    x,y=map(quality,arrays);assert x['known_f1_n']==y['known_f1_n'] and x['ap_classes']==y['ap_classes']
    emp.append(dict(cell=cell,mask='+'.join(ks),deterministic=ks[0],draw=draw+1,n=len(g),support=x['support'],known=x['pos']+x['neg'],f1_positions=x['known_f1_n'],ap_classes=x['ap_classes'],det_f1=x['known_f1'],det_map=x['known_map'],rand_f1=y['known_f1'],rand_map=y['known_map']))
 put('one-draw.csv',out);put('one-draw-empirical.csv',emp)
 print('PASS',len(out),'conditional expectation checks,',tests,'enumeration subchecks,',len(emp),'empirical pairs')
if __name__=='__main__':run()
