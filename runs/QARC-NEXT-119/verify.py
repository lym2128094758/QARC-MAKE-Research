"""Independent finite truth tables and readback. No solver code in certificate predicates."""
import json,sys,gzip,csv,math,itertools,hashlib,random
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from qarc_core.engine import solve
if not __debug__:raise RuntimeError('assertions required')
def path(i,f):return root/'runs'/f'QARC-NEXT-{i:03}'/f
def validate(s,E,d,post,B):
 assert len(d)==len(set(d))<=B and all(0<=j<len(s) for j in d)
 y=[(v>=.9)^(i in d) for i,v in enumerate(s)]
 assert post==[i for i,v in enumerate(y) if v]
 return sum(int(y[b] and not y[a]) for a,b in E)
def unit():
 rng=random.Random(119);ncase=0
 for n in range(1,9):
  for _ in range(60):
   E=[(a,b) for a in range(n) for b in range(a+1,n) if rng.random()<.4]
   s=[rng.choice([0,.8999999999999999,.9,1]) for j in range(n)];B=rng.randrange(n+1)
   r=solve(s,E,B,'minimum');d=r['changed']
   allsets=[]
   for k in range(B+1):
    for w in itertools.combinations(range(n),k):
     y=[int(v>=.9)^(j in w) for j,v in enumerate(s)]
     if all(y[a]>=y[b] for a,b in E) and not any(u<=set(w) for u in allsets):allsets.append(frozenset(w))
   if r['conflicts']:
    assert set(allsets)=={frozenset(c['changed']) for c in r['candidates']}
    assert bool(allsets)==bool(d)
    if d:assert len(d)==len(allsets[0]) and not validate(s,E,d,r['repaired'],B)
   else:assert not d and r['scores']==s
   ncase+=1
 for s,E,b in [([float('nan')],[],0),([float('inf')],[],0),([],[],0),([.1],[(0,1)],1),([.1],[(0,0)],1),([.1],[],-1)]:
  try:solve(s,E,b)
  except ValueError:continue
  raise AssertionError('invalid input passed')
 print('PASS brute force',ncase,'and six invalid inputs')
def verify(i):
 a=93 if i==115 else 117
 z=json.load(gzip.open(path(a,'visual.json.gz')));ix={r['rank']:r for r in z['rows']};assert len(ix)==len(z['rows'])
 seen=set();counts={}
 for r in csv.DictReader(path(i,'paired.csv').open()):
  k=int(r['rank']);m=r['mode'];assert (k,m) not in seen;seen.add((k,m))
  row=ix[k];d=list(map(int,r['changes'].split()));s=[v/(25*2**40) for v in row['s']]
  post=[j for j,v in enumerate(s) if (v>=.9)^(j in d)]
  left=validate(s,z['edges'],d,post,8)
  assert left==int(r['after']) and (r['status']!='AUTO_REPAIR' or left==0)
  assert int(r['gain'])==sum(str(j) in row['known'] and row['known'][str(j)]==(j in post) for j in d)
  assert int(r['harm'])==sum(str(j) in row['known'] and row['known'][str(j)]!=(j in post) for j in d)
  assert int(r['unknown'])==sum(str(j) not in row['known'] for j in d)
  assert int(r['fp'])+int(r['fn'])==sum((int(j) in post)!=v for j,v in row['known'].items())
  counts[m]=counts.get(m,0)+int(r['gain'])-int(r['harm'])
  if i==117 and m=='selective':assert d==solve(s,z['edges'])['changed']
 assert len(seen)==len(ix)*(10 if i==115 else 9)
 assert counts=={r['mode']:int(r['net']) for r in csv.DictReader(path(i,'summary.csv').open())}
 print('PASS',i,len(seen),counts)
if __name__=='__main__':
 unit();verify(115)
 if '--dev' not in sys.argv:verify(117)
