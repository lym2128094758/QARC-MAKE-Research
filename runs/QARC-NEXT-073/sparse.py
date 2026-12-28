"""Separation in row-difference coordinates. Certificate contains row indices and rational coefficients."""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import json,time
H=Path(__file__).resolve().parent
def data(a,n):
 X=np.array([[(t>>i)&1 for i in range(n)] for t in a],dtype=np.int64)
 S=X@X.sum(0);J=np.flatnonzero(S==S.min())
 return X,J
def decide(a,n):
 X,J=data(a,n)
 if len(J)==len(a):return {'kind':'constant','steps':0}
 # A maximal independent subset suffices. Verify every positive answer against all rows.
 from scipy.linalg import qr
 Y=X-X[0];_,r,p=qr(Y.T,mode='economic',pivoting=True)
 I=p[:np.linalg.matrix_rank(r)]
 M=X[J]@Y[I].T
 L=linprog(np.zeros(len(I)),A_ub=-M,b_ub=-np.ones(len(J)),bounds=(None,None))
 if L.success:w=L.x;idx=I;kind='separate'
 elif L.status==2:
  L=linprog(np.zeros(len(J)),A_eq=np.vstack([M.T,np.ones(len(J))]),b_eq=[0]*len(I)+[1])
  if not L.success:raise ArithmeticError(L.message)
  w=L.x;idx=J;kind='equal'
 else:raise ArithmeticError(L.message)
 return dict(kind=kind,steps=L.nit,pairs=[[int(i),str(F(float(t)).limit_denominator(10**7))] for i,t in zip(idx,w) if abs(t)>1e-10])
if __name__=='__main__':
 from sparsecheck import verify
 from collections import Counter
 t=time.perf_counter();c=Counter()
 with (H/'sparse.jsonl').open('w') as f:
  for n in [6,7,8]:
   for j,s in enumerate((H.parent/f'QARC-NEXT-070/n{n}r3.jsonl').open()):
    x=json.loads(s);a=x['a'];cert=decide(a,n)
    assert verify(a,n,cert) and ((cert['kind']=='separate')==(x['status']=='strict'))
    c[cert['kind']]+=1;f.write(json.dumps(dict(n=n,line=j,**cert))+'\n')
 print(c,time.perf_counter()-t)
