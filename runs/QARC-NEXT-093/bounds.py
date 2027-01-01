"""Sharp conditional gain bounds from direct observed labels and a modelled BSC.
The policy is solved before reading the truth annotations. No synthetic answers stored.
"""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import json,csv,sys,io,gzip,collections
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'QARC-NEXT-092'))
from study import loss,policy
sys.path.insert(0,str(H))
from exact93 import certify
@lru_cache(None)
def choose(A,k):
 # The LP value and both saddle distributions are verified exactly before using labels.
 r,p,q=policy(loss(A,k)/k,.1,range(k),'hidden')
 assert certify(A,k,'hidden',[str(F(r).limit_denominator(10**6)),p,q])>=0
 by_t={}
 for t in range(1<<k):
  costs=[F(k-(a^t).bit_count(),k) for a in A];u=sum(costs)/len(A)
  w=F(0)
  for offset,z in p.items():
   ib,a=divmod(int(offset),len(A));j,b=divmod(ib,2)
   w+=F(z)*F(9 if t>>j&1==b else 1,10)*costs[a]
  by_t[t]=u-w
 return by_t
def main():
 for name in ['visual','audio']:
  scores={r['rank']:r['known'] for r in json.load(gzip.open(H/(name+'.json.gz')))['rows']}
  results=[];clusters=collections.defaultdict(list)
  for x in csv.DictReader((H/(name+'-rows.csv')).open()):
   if int(x['m'])==1:continue
   i=int(x['rank']);k=int(x['k']);A=tuple(map(int,x['actions'].split('.')))
   by_t=choose(A,k)
   qq=x['query'].split('.');g=scores[i]
   candidates=[v for t,v in by_t.items() if all(j not in g or g[j]==(t>>bit)&1 for bit,j in enumerate(qq))]
   assert len(candidates)==int(x['completions'])
   results.append(dict(rank=i,k=k,b=x['b'],lower=min(candidates),upper=max(candidates),completions=len(candidates)))
   clusters[i].append((k,by_t,qq))
  intervals=[]
  for i,c in clusters.items():
   q=max(c,key=lambda x:x[0])[2];known=scores[i]
   assert all(q[:k]==qq for k,_,qq in c)
   v=[sum(by_t[t&((1<<k)-1)] for k,by_t,_ in c)/len(c) for t in range(1<<len(q)) if all(j not in known or known[j]==(t>>bit)&1 for bit,j in enumerate(q))]
   intervals.append((min(v),max(v)))
  s=dict(multi=len(results),lower_positive=sum(r['lower']>0 for r in results),upper_negative=sum(r['upper']<0 for r in results),point=sum(r['lower']==r['upper'] for r in results),clusters=len(intervals),cluster_positive=sum(l>0 for l,u in intervals),cluster_negative=sum(u<0 for l,u in intervals),equal_cluster_lower=str(sum(l for l,u in intervals)/len(intervals)),equal_cluster_upper=str(sum(u for l,u in intervals)/len(intervals)))
  print(name,s)
  f=io.StringIO();w=csv.DictWriter(f,list(results[0]),lineterminator='\n');w.writeheader();w.writerows(results)
  for suffix,t in [('bounds.csv',f.getvalue()),('bounds.json',json.dumps(s,indent=1)+'\n')]:
   p=H/(name+'-'+suffix)
   if p.exists() or '--check' in sys.argv:assert p.read_text(encoding='utf8')==t
   else:p.write_bytes(t.encode())
if __name__=='__main__':main()

