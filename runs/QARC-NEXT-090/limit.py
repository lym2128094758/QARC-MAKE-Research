"""LP search for paths that are strictly better all the way to the uninformative channel."""
from exact import *
def find(A,n,i,base):
 import numpy as np
 from scipy.optimize import linprog
 L=np.array(loss(A,n));m=len(A);p=np.where(np.arange(len(L))>>i&1,.25,.75)[:,None]
 I=np.eye(m)
 z=linprog([0]*(3*m)+[1],np.vstack([np.c_[L,np.zeros((len(L),2*m+1))],np.c_[np.zeros_like(L),p*L,(1-p)*L,-np.ones(len(L))],np.c_[-2*I,I,-I,np.zeros(m)],np.c_[-2*I,-I,I,np.zeros(m)]]),np.r_[np.full(len(L),float(base)),np.zeros(len(L)+2*m)],np.c_[np.eye(3).repeat(m,axis=1),np.zeros(3)],np.ones(3))
 assert z.success
 return [str(F(float(x)).limit_denominator(10**7)) for x in z.x[:-1]]
def cert(A,n,i,base,v):
 m=len(A);p,u,w=[list(map(F,v[j*m:(j+1)*m])) for j in range(3)]
 assert all(min(x)>=0 and sum(x)==1 for x in [p,u,w]) and all(abs(a-b)<=2*c for a,b,c in zip(u,w,p))
 L=loss(A,n);assert max(dot(row,p) for row in L)==base
 for t,row in enumerate(L):
  a=F(1 if t>>i&1 else 3,4)
  assert dot(row,u)*a+dot(row,w)*(1-a)<base
def main(check):
 src=json.loads((D/'thresholds.json').read_bytes());path=D/'paths.json';result=json.loads(path.read_bytes()) if check else {}
 for f in sorted((S/'cert').glob('*.json')):
  g=json.loads(f.read_bytes());n=g['n'];A=g['A'];k='.'.join(map(str,A));base=F(g['base']).limit_denominator()
  for i,b in enumerate(src[k]):
   if b!='near':continue
   key=k+':'+str(i)
   if not check:result[key]=find(A,n,i,base)
   try:cert(A,n,i,base,result[key]);src[k][i]='1/2'
   except AssertionError:print('failed',k,i);raise
 print('PASS',len(result),'paths')
 if not check:
  path.write_text(json.dumps(result,indent=1));(D/'exact-thresholds.json').write_text(json.dumps(src,indent=1))
 else:assert src==json.loads((D/'exact-thresholds.json').read_bytes())
if __name__=='__main__':
 import sys
 main('--check' in sys.argv)

