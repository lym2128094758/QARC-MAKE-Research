"""One extra displayed-and-editable node. Strictly a changed contract, not a solution to the original."""
from pathlib import Path
import sys,time,collections
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
def experiment(z,ax,edges,path):
 s=np.array(z['s']);q=z['q'];Q=set(q);a,c,h=path;g=s[c]-s[a]-E*h
 bad=[(int(a[j]),int(c[j]),int(g[j])) for j in np.flatnonzero(g>0) if g[j]>T*((a[j] not in Q)+(c[j] not in Q))]
 common=set.intersection(*({u,v} for u,v,w in bad))
 assert bad and not common&Q and len(common)<=1
 o=np.lexsort((np.argsort(np.argsort(ax)),-s)).tolist();assert o[:4]==q
 mask=sorted(set(range(len(s)))-Q);ix=np.arange(len(mask));lo=np.tile(np.maximum(s-T,0),(len(mask),1));hi=np.tile(np.minimum(s+T,S),(len(mask),1))
 lo[:,q]=hi[:,q]=s[q];lo[ix,mask]=0;hi[ix,mask]=S
 for u,v in reversed(edges):lo[:,u]=np.maximum(lo[:,u],lo[:,v]-E)
 for u,v in edges:hi[:,v]=np.minimum(hi[:,v],hi[:,u]+E)
 ok=np.flatnonzero((lo<=hi).all(1));assert common=={mask[i] for i in ok}
 ret=dict(key=z['key'],axis=z['axis'],model=z['model'],n=len(mask),valid=len(ok),rank=None,displacement=None,change_class=None,candidate=None,obstructions=bad)
 if len(ok):
  i=int(ok[0]);f=mask[i];v=int(np.clip(s[f],lo[i,f],hi[i,f]))
  w=lo[i].copy();w[f]=v
  for u,t in reversed(edges):w[u]=max(w[u],w[t]-E)
  assert max(abs(w[j]-s[j]) for j in mask if j!=f)<=T and abs(v-s[f])>T and all(w[t]-w[u]<=E for u,t in edges) and np.array_equal(w[q],s[q])
  ret.update(rank=o.index(f)+1,candidate=ax[f],displacement=float(abs(v-s[f])/S),change_class=bool((v*2>=S)!=(s[f]*2>=S)),score=int(s[f]),new=v)
 return ret
def main():
 t=time.time();graphs=load(H/'graphs.json');ps={k:paths(*v)[0] for k,v in graphs.items()}
 records=[z for z in read(R/'QARC-NEXT-050/contracts.gz') if z['group']=='A']
 for z in read(R/'QARC-NEXT-051/rn-events.gz'):
  if z['group']=='A' and z['family']=='own':records.append(dict(axis='old601' if z['ds']=='oi' else 'coco',model='rn50',key=z['key'],q=z['q'],s=z['scores']))
 results=[];total=[]
 for z in records:
  ds=z['axis'];results.append(experiment(z,*graphs[ds],ps[ds]))
 gz(W/'rescue.gz',results)
 for ds,m in sorted({(z['axis'],z['model']) for z in results}):
  group=[z for z in results if (z['axis'],z['model'])==(ds,m)];sub=[z for z in group if z['valid']]
  row=dict(axis=ds,model=m,events=len(group),roles=sum(z['n'] for z in group),possible=len(sub),impossible=len(group)-len(sub),rate=len(sub)/len(group),uniform=sum(z['valid']/z['n'] for z in group)/len(group),crossing=sum(z['change_class'] for z in sub),mean_delta=np.mean([z['displacement'] for z in sub]) if sub else None)
  for k in (5,8,16,32):row['through_'+str(k)]=sum(z['rank']<=k for z in sub)
  total.append(row);print(row)
 write(W/'rescue.csv',total);print('independent images',len(set(z['key'] for z in results)),len(set(z['key'] for z in results if z['valid'])),'seconds',time.time()-t)
if __name__=='__main__':main()
