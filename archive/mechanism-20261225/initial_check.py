"""Python 3.11+, numpy and scipy. Integer scores use a scale of 100 in random cases."""
from itertools import combinations
import random,json,hashlib
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
# Deep-FlowQuiet/CASM paper-MAKE-E-L0/repro/scripts/step0_confirm.py, unchanged functions
def feasible(fixed, C, tau):
    m = N
    r, col, val, b = [], [], [], []
    row = 0

    def add(entries, rhs):
        nonlocal row
        for j, v in entries:
            r.append(row)
            col.append(j)
            val.append(v)
        b.append(rhs)
        row += 1

    for a, ch in EDGES:
        add([(ch, 1.0), (a, -1.0)], EPS)
    for v in range(N):
        if v in fixed:
            continue
        add([(v, 1.0)], C[v] + tau)
        add([(v, -1.0)], -C[v] + tau)
    A = coo_matrix((val, (r, col)), shape=(row, m)).tocsr()
    bounds = [((C[v], C[v]) if v in fixed else (0, 1)) for v in range(N)]
    return linprog(np.zeros(m), A_ub=A, b_ub=np.array(b), bounds=bounds, method="highs").success


def l0_le1(Qset, C, tau):
    if feasible(Qset, C, tau):
        return 0
    for q in Qset:
        if feasible(Qset - {q}, C, tau):
            return 1
    return 2



# verify_l1_cert.py, unchanged matrix builder
def build_ab_c(anchor, C, tau):
    m = 3 * N
    c = np.zeros(m)
    for q in anchor:
        c[N + q] = 1.0
        c[2 * N + q] = 1.0
    r, col, val, b = [], [], [], []
    row = 0

    def add(entries, rhs):
        nonlocal row
        for j, v in entries:
            r.append(row)
            col.append(j)
            val.append(v)
        b.append(rhs)
        row += 1

    for a, ch in EDGES:
        add([(ch, 1.0), (a, -1.0)], EPS)
    for v in range(N):
        if v in anchor:
            continue
        add([(v, 1.0)], C[v] + tau)
        add([(v, -1.0)], -C[v] + tau)
    for q in anchor:
        add([(q, 1.0), (N + q, -1.0)], C[q])
        add([(q, -1.0), (2 * N + q, -1.0)], -C[q])
    for v in range(N):
        add([(v, 1.0)], 1.0)
        add([(v, -1.0)], 0.0)
    for q in range(N):
        add([(N + q, -1.0)], 0.0)
        add([(2 * N + q, -1.0)], 0.0)
    A = coo_matrix((val, (r, col)), shape=(row, m)).tocsr()
    return A, np.array(b), c



N=4
EPS=.1
EDGES=[(0,1),(0,2),(0,3)]
C=np.array([.4,.8,.78,.76])
Q=set(range(4))
old=[l0_le1({q},C,.2) for q in range(4)]+[l0_le1(Q,C,.2)]
assert old==[1,1,1,1,2],old
# True L1 optimum .15 on a single edge. Anchor child = .75; parent fixed by tau=0 at .5
N=2
EDGES=[(0,1)]
A,b,c=build_ab_c({1},np.array([.5,.75]),0.)
res=linprog(c,A_ub=A,b_ub=b,bounds=(None,None))
assert res.success and abs(res.fun-.15)<1e-12
lam=-res.ineqlin.marginals
# Increase multiplier of -child - minus <= -.75.
assert b[4]==-.75
lam[4]+=5e-7
lower=float(-lam@b)
err=float(np.max(abs(A.T@lam+c)))
accepted=bool(lam.min()>=-1e-12 and err<=1e-6 and abs(lower-res.fun)<=1e-6 and lower>.15+1e-9)
assert accepted
def subsets(q,limit):
 for k in range(min(len(q),limit)+1):
  yield from map(set,combinations(sorted(q),k))
# Exhaustive reference: fix, release or box each node, propagate upper bounds in topological order
def feasible_ref(F,S):
 u=[C[i] if i in F else 100 if i in S else min(C[i]+t,100) for i in V]
 for i,j,w in edges:
  u[j]=min(u[j],u[i]+w)
 return all(u[i]>=(C[i] if i in F else 0 if i in S else C[i]-t) for i in V)
def brute(q,old=False):
 for S in subsets(q,len(q)):
  if feasible_ref(q-S,set() if old else S):return len(S)
 return 999
def withdraw(q,d):
 for R in subsets(q,len(q)):
  if any(feasible_ref(q-R-S,S) for S in subsets(q-R,d)):return len(R)
 return 999
def match(B,U,skip=False):
 # B: nodes with background box; U: candidates to fix to their original score
 if any(C[j]-C[i]>D[i][j]+2*t for i in B for j in B):return 999
 T=B-Q if skip else B
 h=[i for i in sorted(U) if all(C[i]-C[j]<=D[j][i]+t and C[j]-C[i]<=D[i][j]+t for j in T)]
 if not h:return len(U)
 M=csr_matrix([[int(C[j]-C[i]>D[i][j]) for j in h] for i in h])
 return len(U)-len(h)+int(sum(maximum_bipartite_matching(M,perm_type='column')>=0))
def bymatch(d,skip=False):
 return min(match(V-S,Q-S,skip) for S in subsets(Q,d))
# Independent MILP using three blocks z, change, withdraw. Integer score scale 0..100.
from scipy.optimize import milp, Bounds, LinearConstraint
def mip(d):
 rows=[];rhs=[]
 def add(entries,bound):
  v=np.zeros(3*n)
  for i,a in entries:v[i]+=a
  rows.append(v);rhs.append(bound)
 for i,j,w in edges:add([(j,1),(i,-1)],w)
 for i in V:
  if i in Q:
   add([(i,1),(n+i,-(100-C[i])),(2*n+i,-min(t,100-C[i]))],C[i])
   add([(i,-1),(n+i,-C[i]),(2*n+i,-min(t,C[i]))],-C[i])
   add([(n+i,1),(2*n+i,1)],1)
  else:
   add([(i,1)],C[i]+t);add([(i,-1)],t-C[i])
 if d is not None:add([(n+i,1) for i in Q],d)
 cost=np.zeros(3*n)
 k=n if d is None else 2*n
 cost[k:k+n]=1
 b=np.array([int(i in Q) for i in range(n)])
 out=milp(cost,integrality=[0]*n+[1]*(2*n),bounds=Bounds(0,np.r_[np.full(n,100),b,b if d is not None else 0*b]),constraints=LinearConstraint(np.array(rows),-np.inf,rhs))
 if out.status==2:return 999
 assert out.success and abs(out.fun-round(out.fun))<1e-6
 return round(out.fun)
mip_errors=[0,0]
random.seed(20261225)
counts=dict(l0=0,strict=0,budget1=0,skip_half_wrong=0,old_denom=0,new_denom=0,both=0,old_only=0,new_only=0,old_hidden=0,new_hidden=0,old_fp_common=0,old_fn_common=0)
for _ in range(3000):
 n=random.randint(4,9);V=set(range(n))
 C=[random.randint(0,100) for i in V];t=random.choice([10,15,20,30])
 edges=[(i,j,random.choice([0,5,10])) for i,j in combinations(range(n),2) if random.random()<.32]
 Q=set(sorted(V,key=lambda i:-C[i])[:4])
 D=[[0 if i==j else 1000 for j in V] for i in V]
 for i,j,w in edges:D[i][j]=w
 for k in V:
  for i in range(k):
   for j in range(k+1,n):D[i][j]=min(D[i][j],D[i][k]+D[k][j])
 e=brute(Q);r=withdraw(Q,1)
 if _<500:
  mip_errors[0]+=int(mip(None)!=e)
  mip_errors[1]+=int(mip(1)!=r)
 counts['l0']+=int(e!=match(V-Q,Q))
 counts['strict']+=int(withdraw(Q,0)!=bymatch(0))
 counts['budget1']+=int(r!=bymatch(1))
 counts['skip_half_wrong']+=int(r!=bymatch(1,True))
 a=all(brute({q},True)<=1 for q in Q);b1=all(brute({q})<=1 for q in Q)
 x=brute(Q,True)>1;y=e>1
 for key,val in [('old_denom',a),('new_denom',b1),('both',a and b1),('old_only',a and not b1),('new_only',b1 and not a),('old_hidden',a and x),('new_hidden',b1 and y),('old_fp_common',a and b1 and x and not y),('old_fn_common',a and b1 and y and not x)]:counts[key]+=int(val)
print(json.dumps(dict(mip_errors=mip_errors,scipy=scipy.__version__,old_star=old,LP=res.fun,lower=lower,residual=err,accepted=accepted,seed=20261225,n=3000,counts=counts),indent=2))
