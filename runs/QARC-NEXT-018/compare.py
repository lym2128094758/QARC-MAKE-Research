"""Retrospective identity comparison only. Neither solve nor certify imports this script."""
from verify import *
from platform import python_version
import scipy,numpy,subprocess
base='1e350f81b08322d9d8934695e2a6036cc6c2256c'
R=O.parents[2]
for f in ('conflicts.jsonl.gz','three.json','common.json','cell25.json','old601.json'):
    assert subprocess.check_output(['git','show',base+':runs/QARC-NEXT-018/evidence/'+f],cwd=R)==(O/f).read_bytes()
print('sealed proof',base,'python',python_version(),'numpy',numpy.__version__,'scipy',scipy.__version__)
new={(c,u):(q,k) for c,u,q,t,k,bad in rows('conflicts')}
with gzip.open(O.parents[1]/'QARC-NEXT-016/evidence/obstructions.jsonl.gz','rb') as f:
    old={(c,u):(q,len(proof)) for c,u,q,proof in map(json.loads,f)}
assert old==new
print('identity, ordered queries and length agree',len(old),'triple keys',sum(k==3 for q,k in old.values()),'distinct triple images',len({u for (c,u),(q,k) in new.items() if k==3}))
x=read('common')
assert [(x['edges'][e]) for e in (334,335,336)]==[[103,121],[134,121],[284,121]]
for v,i,A,j,B in read('common-pairs'):
    if len(A+B)>2:print('child',v,'records',i,j,'parents',[x['edges'][e][0] for e in A],[x['edges'][e][0] for e in B])
print('lower bound contributions',Counter(len(A+B) for v,i,A,j,B in read('common-pairs')))
