"""Decompose what generates multiple optima and whether a simpler policy is identical."""
import collections as co,sys,json,hashlib,gzip,csv,itertools,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1]
def check(n):
 home=R/('QARC-NEXT-'+n)
 with gzip.open(home/'decisions.gz') as f:
  by=co.defaultdict(dict)
  for x in map(json.loads,f):by[x['group'],x['axis'],x['model'],x['key']][x['b']]=x
 tally=co.defaultdict(co.Counter);special=[];examples=[]
 for k,data in by.items():
  p,q=data[0],data[1];v=tally[k[:3]]
  v['total']+=1
  shadow={m^(1<<j) for m in p['opt'] for j in range(4) if m>>j&1}
  actual=set(q['opt']);drop=p['r']-q['r']
  if drop==1:assert shadow<=actual
  if drop!=1 or shadow!=actual:special.append(dict(identity=k,drop=drop,shadow=sorted(shadow),observed=sorted(actual)))
  v['drop_one']+=int(drop==1);v['shadow_exact']+=int(shadow==actual)
  v['outside_shadow']+=int(bool(actual-shadow));v['multiple']+=int(len(actual)>1)
  a=q['act'];y=q['y'];w=[sum(c<<j for j,c in enumerate(t)) for t in itertools.product(*[([0,1] if z<0 else [z]) for z in y])]
  assert len(a)>0 and all(m.bit_count()==q['r'] for m in actual)
  def get(m,c,truth):return (truth&m).bit_count()+c*((15^truth)&(15^m)).bit_count()
  def effect(m,c,truth):return (get(m,c,truth)-get(a['exact'],c,truth))/4
  for method,m in a.items():
   v[method+'_equals_exact']+=int(m==a['exact'])
   v[method+'_optimal_count']+=int(m in actual)
   diff=[effect(m,1,t) for t in w]
   reverse=[t for t in w if effect(m,.25,t)*effect(m,4,t)<0]
   v[method+'_can_reverse']+=int(bool(reverse))
   if m in actual:assert not reverse
   if max(diff)<0 or min(diff)>0:
    examples.append(dict(identity=k,method=method,delta=[min(diff),max(diff)],left=a['exact'],right=m))
  v['score_equals_lowest']+=int(a['score']==a['lowest']);v['gap_equals_violation']+=int(a['gap']==a['violation'])
  v['zero_min_edit']+=int(sum(abs(q['x'][j]-x) if j>=0 else 0 for j,x in [q['edits'][str(a['exact'])]])==0)
  # Count ties AFTER minimizing displacement, at mask level.
  def cost(m):
   j,x=q['edits'][str(m)];return abs(q['x'][j]-x) if j>=0 else 0
  d=min(map(cost,actual));v['min_distance_ties']+=int(sum(cost(m)==d for m in actual)>1)
  v['score_disagrees_on_unique_distance']+=int(a['score']!=a['exact'] and sum(cost(m)==d for m in actual)==1)
 out={'cells':{'/'.join(k):dict(v) for k,v in tally.items()},'non_shadow':special,'certain_cases':examples}
 (H/(n+'-challenge.json')).write_text(json.dumps(out,indent=1)+'\n')
 print(n,'cases',len(by),'non-shadow',len(special),'identified wins or losses',len(examples))
if __name__=='__main__':check(sys.argv[1])
