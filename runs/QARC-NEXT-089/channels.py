from noise import *
from pathlib import Path
def robust(L,i,channels):
 W=[];m=L.shape[1]
 for fp,fn in channels:
  p=np.where(np.arange(len(L))>>i&1,fn,1-fp)[:,None]
  W.append(np.c_[p*L,(1-p)*L])
 return lp(np.vstack(W),m,2)[0]/6
def normal(L,i,e):
 p=np.where(np.arange(len(L))>>i&1,e,1-e)
 M=np.column_stack([p*L[:,a]+(1-p)*L[:,b] for a in range(9) for b in range(9)])
 return lp(M,81,1)[0]/6
A=[15,30,39,43,45,46,54,58,60];L=loss(A,6)
for row in list(csv.reader((D.parent/'pilot/results.csv').open(encoding='utf-8-sig')))[1:]:
 for j,r in enumerate(row[1:]):assert abs(normal(L,j,float(row[0]))-float(r))<1e-9
print('PASS 48 pure-pair LPs')
for e in [0,.05,.1,.2,.249,.25,.3,.5,.7,.9,1]:
 print(e,*[round(robust(L,0,c),9) for c in [[(e,e)],[(0,0),(e,e)],[(e,0)],[(0,e)],list(itertools.product([0,e],repeat=2))]])
for j,e in enumerate([.3,.05,.1,.1,.1,.4]):print('vary',j,e,robust(L,j,[(e,e)]))
# Fully adversarial truth-specific flip upper bound e: either endpoint per row.
for e in [.1,.2,.3]:print('truth-dependent',e,robust(L,0,[(0,0),(e,e)]))
print('unknown [0,1]',robust(L,0,[(0,0),(1,1)]))
