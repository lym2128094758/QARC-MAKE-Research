"""Held axis/model recheck. Independent test of structural certificate on all additional alarms."""
from pathlib import Path
import sys,time
W=Path(__file__).resolve().parent
for n in ['045','046']:sys.path.insert(0,str(W.parent/('QARC-NEXT-'+n)))
from engine import *
from projection import solve as family
def main(m):
 t=time.time();graphs=load(H/'graphs.json');ps={k:paths(*v)[0] for k,v in graphs.items()};out=[];negative=[];cells=collections.defaultdict(collections.Counter)
 for x in read(W/(m+'-events.gz')):
  axis=x.get('axis','coco' if x['ds']=='coco' else 'old601');ax,edges=graphs[axis];a,c,h=ps[axis];s=np.array(x['scores' if m=='rn' else 's'])
  q=x['q'];g=s[c]-s[a]-E*h
  Q=set(q);positive=[(int(a[i]),int(c[i]),int(g[i])) for i in np.flatnonzero(g>0)]
  high=[(u,v,w) for u,v,w in positive if w>T and u in Q and v in Q]
  forced={u for a1,b1,w in positive if w>T and len(Q&{a1,b1})==1 for u in Q&{a1,b1}}
  crit=all({a1,b1}<=forced for a1,b1,_ in high)
  masks=[]
  for b in range(2):
   orbit=family(q,positive,T,b);M=sorted(sum(1<<q.index(i) for i in y) for y in orbit.enumerate_small())
   masks.append(M)
  F,G=masks
  assert G==x['opt']
  shadow={z^(1<<i) for z in F for i in bits(z)}
  exact=shadow==set(G)
  if crit:assert exact and len(G)>1
  cell=(x['ds'],x.get('cal','standardized'),x['family']);v=cells[cell];v.update(dict(total=1,cert=int(crit),strict_drop=int(F[0].bit_count()>G[0].bit_count()+1),extra=int(bool(set(G)-shadow)),shadow=int(exact),unique=int(len(G)==1),internal=int(bool(high))))
  z=dict(cell=cell,key=x['key'],base=F,after=G,forced=[q.index(i) for i in forced],heavy=high,certificate=crit,exact_shadow=exact)
  out.append(z)
  if len(G)==1 or not exact:negative.append(dict(**z,q=q,x=s[q].tolist(),threshold=T))
 gz(W/(m+'-structure.gz'),out);dump(W/(m+'-exceptions.json'),negative)
 write(W/(m+'-structure.csv'),[dict(ds=k,cal=r,query=q,**v) for (k,r,q),v in cells.items()])
 print(m,len(out),len(negative),len(set(r['key'] for r in negative)),time.time()-t)
if __name__=='__main__':main(sys.argv[1])
