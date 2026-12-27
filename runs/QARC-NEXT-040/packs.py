"""Search for disjoint projection-conflict certificates. Verify by direct set arithmetic, not solver tolerances."""
import os,json,gzip,itertools
from collections import defaultdict
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')
def pack(ds):
    by=defaultdict(list);edges=[]
    with gzip.open(H/(ds+'-supports.jsonl.gz')) as f:
        for i,(_,_,_,_,_,s,r) in enumerate(map(json.loads,f)):
            for j,v in enumerate(s):by[v].append((i,sorted(set(t[j] for t in r))))
    for v,p in by.items():
        for (i,a),(j,b) in itertools.combinations(p,2):
            if a and b and not set(a)&set(b):edges.append([v,i,a,j,b])
    if not edges:return []
    n=len(edges)
    rows=[z[ix] for z in edges for ix in (1,3)]
    A=coo_matrix((np.ones(len(rows)),(rows,np.repeat(np.arange(n),2)))).tocsr()
    opt=milp(-np.ones(n),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,0,1),options={'mip_rel_gap':0.})
    assert opt.success
    selected=[e for e,b in zip(edges,opt.x) if b>.5]
    assert len({r[j] for r in selected for j in (1,3)})==2*len(selected)
    return selected
if __name__=='__main__':
    book={ds:pack(ds) for ds in ('common','old601','wordnet')}
    print({ds:len(p) for ds,p in book.items()})
    (H/'packs.json').write_bytes(json.dumps(book,separators=(',',':')).encode()+b'\n')
