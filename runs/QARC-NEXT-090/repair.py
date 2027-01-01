"""Rational reconstruction on active faces. Reject if exact independent verifier fails."""
from exact import *
import sympy as sy
def reconstruct(A,n,e,r,idx,mode):
 if r[0]==0 and not r[2]:return [0,r[1],{'0':'1'}]
 L=loss(A,n);m=len(A);T=len(L);ng=len(idx);v,x,y=r
 P=vec(x,2*m*ng);Q=vec(y,T);ip=[i for i,a in enumerate(P) if a];iq=[j for j,a in enumerate(Q) if a]
 den=e.denominator
 def a(t,h):
  j,b=divmod(h//m,2);return L[t][h%m]*(den-e.numerator if t>>idx[j]&1==b else e.numerator)
 w=[[a(t,h) for h in ip] for t in range(T)]
 costs=[sum(c*float(P[h]) for c,h in zip(row,ip)) for row in w]
 eq=[];rhs=[]
 def add(row,b):eq.append(row);rhs.append(b)
 for t,c in enumerate(costs):
  if abs(c/den-v)<1e-10:add(w[t]+[-1],0)
 for j in range(ng):
  add([int(h//(2*m)==j)*(1-2*((h//m)%2)) for h in ip]+[0],0)
  if mode=='uniform':add([int(h//m==2*j) for h in ip]+[0],F(1,ng))
 add([int(h//m%2==0) for h in ip]+[0],1)
 def sol(guess):
  mat,piv=sy.Matrix([l+[b] for l,b in zip(eq,rhs)]).rref()
  assert len(guess) not in piv
  out=list(map(F,guess))
  for i,c in enumerate(piv):out[c]=F(mat[i,-1])-sum(F(mat[i,j])*out[j] for j in range(len(out)) if j not in piv)
  return out
 pp=sol([P[h] for h in ip]+[F(v*den)]);val=pp.pop()
 eq=[];rhs=[];add([1]*len(iq),1)
 for j in range(ng):
  pair=[]
  for b in range(2):
   hs=range(m*(2*j+b),m*(2*j+b+1))
   sc={h:sum(float(Q[t])*a(t,h) for t in iq) for h in hs};h0=min(sc,key=sc.get);pair.append(h0)
   for h in hs:
    if h!=h0 and (P[h] or abs(sc[h]-sc[h0])/den<1e-10):add([a(t,h)-a(t,h0) for t in iq],0)
  if mode!='uniform' and any(P[h] for h in range(2*j*m,(2*j+2)*m)):add([sum(a(t,h) for h in pair) for t in iq],val)
 qq=sol([Q[t] for t in iq])
 z=[v,{str(i):str(val) for i,val in zip(ip,pp) if val},{str(i):str(val) for i,val in zip(iq,qq) if val}]
 check(A,n,e,z,idx,mode)
 return z
def run():
 N=0
 for f in sorted((S/'cert').glob('*.json')):
  g=json.loads(f.read_bytes());A=g['A'];n=g['n'];dirty=False
  for mode,idx,tab in [('fixed',[i],p) for i,p in enumerate(g['positions'])]+[(m,list(range(n)),g[m]) for m in ('hidden','uniform')]:
   for e,r in tab.items():
    if e=='numerical_bracket':continue
    try:check(A,n,F(e),r,idx,mode)
    except AssertionError:
     print(f.stem,mode,idx,e,flush=True);tab[e]=reconstruct(A,n,F(e),r,idx,mode);N+=1;dirty=True
  if dirty:f.write_text(json.dumps(g,separators=(',',':')))
 print('repaired',N)
if __name__=='__main__':run()


