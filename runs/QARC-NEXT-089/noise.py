from pathlib import Path
import numpy as np,itertools,json,sys,csv,time
from fractions import Fraction as F
from scipy.optimize import linprog
D=Path(__file__).resolve().parent
def loss(A,k):
 # truth 1 means keep
 L=np.array([[sum((a>>j&1)==(t>>j&1) for j in range(k)) for a in A] for t in range(1<<k)])
 return L-L.min(1)[:,None]
def lp(M,m,groups,weights=None):
 n=len(M);eq=np.kron(np.eye(groups),np.ones((1,m)))
 z=linprog([0.]*(m*groups)+[1],np.c_[M,-np.ones(n)],np.zeros(n),np.c_[eq,np.zeros(groups)],np.ones(groups) if weights is None else weights,bounds=[(0,None)]*(m*groups)+[(None,None)])
 assert z.success,z.message
 return z.fun,z.x[:-1],-z.ineqlin.marginals
def solve(L,i,e,fn=None):
 if fn is None:fn=e
 p=np.where(np.arange(len(L))>>i&1,fn,1-e)[:,None]
 return lp(np.c_[p*L,(1-p)*L],L.shape[1],2)
def rat(x):return str(F(float(x)).limit_denominator(10**7))
def brief(x):return {i:rat(a) for i,a in enumerate(x) if a>1e-9}
if __name__=='__main__':
 A=[15,30,39,43,45,46,54,58,60];L=loss(A,6)
 for i in (0,1):
  for e in [0,.1,.2,.249,.25,.3,.5]:
   v,p,q=solve(L,i,e);print(i,e,rat(v),brief(p),brief(q))
