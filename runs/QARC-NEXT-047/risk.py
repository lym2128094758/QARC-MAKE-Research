"""All completions, paired identification and truth-restricted sensitivity. No fit or decision reads truth."""
import sys,math,time
from pathlib import Path
H0=Path(__file__).resolve().parent
sys.path.insert(0,str(H0.parent/'QARC-NEXT-045'))
from engine import *
def evaluate(row,ax,closure,c):
 y=row['y'];opt=row['opt'];q=row['q'];exact=row['act']['exact']
 worlds=[w for w in range(16) if all(t<0 or (w>>j&1)==t for j,t in enumerate(y))]
 strict=[w for w in worlds if not any((w>>j&1) and not (w>>i&1) for i,u in enumerate(q) for j,v in enumerate(q) if (u,v) in closure)]
 def loss(m,w):return ((w&m).bit_count()+c*((15^m)&(15^w)).bit_count())/4
 actions={name:[m] for name,m in row['act'].items()};actions.update(uniform24=row['draws'],uniform_opt=opt)
 gains={};oracle=[min(loss(m,w) for m in opt) for w in worlds];worst=[max(loss(m,w) for m in opt) for w in worlds]
 for name,vals in actions.items():
  costs=[sum(loss(m,w) for m in vals)/len(vals) for w in worlds];diff=[v-loss(exact,w) for w,v in zip(worlds,costs)]
  ss=[v for w,v in zip(worlds,diff) if w in strict]
  def mean(j):return sum((m>>j)&1 for m in vals)/len(vals)
  width=sum((1+c)*abs(mean(i)-(exact>>i&1))/4 for i,t in enumerate(y) if t<0)
  assert abs(width-(max(diff)-min(diff)))<1e-10
  if name in ['score','gap','regret','uniform_opt']:assert set(vals)<=set(opt)
  gains[name]=[min(costs),max(costs),min(diff),max(diff),max(v-o for v,o in zip(costs,oracle)),min(ss,default=None),max(ss,default=None),width]
 informed=min(opt,key=lambda m:max(loss(m,w)-o for w,o in zip(worlds,oracle)))
 return dict(oracle=[min(oracle),max(oracle)],bad=[min(worst),max(worst)],with_annotations=informed,strict_worlds=len(strict),worlds=len(worlds),out=gains)
def run(src,out):
 graphs=load(src/'graphs.json');closure={}
 for ds,(ax,e) in graphs.items():
  (a,b,h),_,_=paths(ax,e);closure[ds]=set(zip(a,b))
 rows=list(read(src/'decisions.gz'));result=[];start=time.time()
 for i,z in enumerate(rows):
  for c in [.25,.5,1,2,4]:
   result.append(dict(i=i,c=c,**evaluate(z,graphs[z['axis']][0],closure[z['axis']],c)))
 gz(out,result);print(src.name,len(rows),len(result),'inconsistent contracts',sum(x['strict_worlds']==0 and x['c']==1 for x in result),'seconds',time.time()-start)
if __name__=='__main__':
 for n in sys.argv[1:] or ['045','050']:run(R/('QARC-NEXT-'+n),H0/(n+'-risk.gz'))
