"""Policy tests, change in displayed scores and deployment deferral. Never alter primary policies."""
import sys,time
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
def audit(n):
 h=R/f'QARC-NEXT-{n}';out=[];aggregate=collections.defaultdict(list);start=time.time()
 for z in read(h/'decisions.gz'):
  x=z['x'];opt=z['opt'];g=z['act'];r=z['r'];assert g['exact'] in opt
  assert sum(x[j] for j in bits(g['score']))==min(sum(x[j] for j in bits(m)) for m in opt)
  regret=lambda m:max((m&~w).bit_count() for w in opt)
  assert regret(g['regret'])==min(map(regret,opt))
  assert sum(z['inc'][j] for j in bits(g['gap']))==max(sum(z['inc'][j] for j in bits(m)) for m in opt)
  assert len(z['draws'])==24 and all(m.bit_count()>=r for m in z['draws'])
  for method,m in g.items():
   j,v=z['edits'][str(m)];display=[None if m>>k&1 else v if j==k else w for k,w in enumerate(x)]
   assert sum(w is not None and w!=x[k] for k,w in enumerate(display))<=z['b']
   assert all(w is None or 0<=w<=S for w in display)
   out.append(dict(group=z['group'],axis=z['axis'],model=z['model'],b=z['b'],key=z['key'],method=method,removed=m,edited=j,displacement=abs(x[j]-v)/S if j>=0 else 0,positive_before=sum(w>=S//2 for w in x),positive_after=sum(w is not None and w>=S//2 for w in display),retained_negative_truth=sum(w is not None and y==0 for w,y in zip(display,z['y'])),negative_truth_above_half=sum(w is not None and w>=S//2 and y==0 for w,y in zip(display,z['y'])),defer_candidates=len(opt) if len(opt)>1 else 0))
  for j,y in enumerate(z['y']):
   if y!=-1:aggregate[z['group'],z['axis'],z['model'],z['b'],int(z['inc'][j]>0),int(x[j]*5//S)].append((y,x[j]/S))
 write(W/(n+'-display.csv'),out)
 write(W/(n+'-support.csv'),[dict(group=g,axis=a,model=m,b=b,conflict=f,bin=k,n=len(v),positive=sum(y for y,x in v),avg_score=np.mean([x for y,x in v]),brier=np.mean([(x-y)**2 for y,x in v])) for (g,a,m,b,f,k),v in aggregate.items()])
 print(n,len(out),'actions validated',time.time()-start)
if __name__=='__main__':
 for n in sys.argv[1:] or ['045','050']:audit(n)
