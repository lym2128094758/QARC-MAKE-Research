"""Validate game values through coordinate marginals instead of payoff matrices."""
from pathlib import Path
import sys,functools,time
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W))
from complete import *
from scipy.sparse import eye,bmat,csr_matrix
@functools.lru_cache(None)
def compact(f,k):
 X=np.array([[int(x>>i&1) for i in range(k)] for x in f],float);n=len(f);r=X[0].sum()
 if n==1:return 0.,0.,[1.],[1.]
 # max t s.t. X p >= t, p = X' w, sum w=1
 C=csr_matrix(X);ones=csr_matrix(np.ones((n,1)))
 eq=bmat([[C.T,-eye(k),None],[ones.T,None,csr_matrix((1,1))]],format='csr')
 ub=bmat([[csr_matrix((n,n)),-C,ones]],format='csr')
 res=linprog(np.r_[np.zeros(n+k),-1],A_ub=ub,b_ub=np.zeros(n),A_eq=eq,b_eq=np.r_[np.zeros(k),1.],bounds=[(0,None)]*(n+k)+[(None,None)],method='highs')
 assert res.success
 w=res.x[:n];v=-res.ineqlin.marginals
 assert abs(sum(v)-1)<1e-7 and abs(sum(w)-1)<1e-7 and min(w)>=-1e-7 and min(v)>=-1e-7
 t=res.x[-1];assert min(X@(X.T@w))>=t-1e-7 and max(X@(X.T@v))<=t+1e-7
 return 2*(r-min(X@X.mean(0))),2*(r-t),w.tolist(),v.tolist()
def check(n):
 src=R/('QARC-NEXT-'+n);g=load(src/'graphs.json');ps={k:paths(*v)[0] for k,v in g.items()}
 obs=list(read(src/'contracts.gz'));rows=[];cert=[];t=time.time()
 for v in csv.DictReader((W/(n+'-complete.csv')).open()):
  z=obs[int(v['index'])];s=np.array(z['s']);ax=g[z['axis']][0];k=int(v['k']);b=int(v['b']);q=np.lexsort((np.argsort(np.argsort(ax)),-s)).tolist()[:k]
  idx={u:j for j,u in enumerate(q)};a,c,h=ps[z['axis']];gap=s[c]-s[a]-h*E
  gaps=[(idx.get(int(a[l]),-int(a[l])-1),idx.get(int(c[l]),-int(c[l])-1),int(gap[l])) for l in np.flatnonzero(gap>0)]
  F=project(range(k),gaps,T,b);opts,upper=family(F);assert upper==len(opts)==int(v['lower'])==int(v['upper'])
  u,o,w,p=compact(tuple(opts),k)
  if v['minimax']:assert abs(float(v['uniform'])-u)<1e-7 and abs(float(v['minimax'])-o)<1e-7
  if u-o>1e-7:cert.append(dict(key=z['key'],index=v['index'],q=q,b=b,opt=opts,primal=w,dual=p))
  rows.append(dict(**v,cohort=z['group'],uniform_norm=u/k,minimax_norm=o/k,improve=int(u-o>1e-7)))
 write(W/(n+'-marginal.csv'),rows);gz(W/(n+'-certificate.gz'),cert)
 print(n,len(rows),len(cert),len(set(x['key'] for x in cert)),collections.Counter(len(x['q']) for x in cert),time.time()-t,flush=True)
if __name__=='__main__':
 for n in ['045','050']:check(n)
