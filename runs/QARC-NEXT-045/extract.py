"""Gather unique historic events and check original decisions by node identity."""
from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent;R=H.parent
for k in ['034','045']:sys.path.insert(0,str(R/('QARC-NEXT-'+k)))
from engine import *
from actions import data,graph,A,raw,token
from scipy.special import expit
def run():
 groups={};graphs={k:graph(k) for k in ['coco','old601','common']}
 dump(H/'graphs.json',graphs)
 ref={(r['g'],r['u']):r for r in read(R/'QARC-NEXT-034/positions.jsonl.gz')}
 cache={}
 for (ds,m,b,u),q,row in raw():
  if (ds,m) not in cache:cache[ds,m]=data(ds,m)[0]
  iid=row['id'];s=cache[ds,m][iid];k=token(ds,iid);z=ref.pop((f'{ds}/{m}/{b}',u));q=sorted(q);assert z['q']==q
  old=groups.setdefault((ds,m,k),dict(axis='old601' if ds=='old' else ds,model=m,group='historic',key=k,s=s.tolist(),q=q,y=z['y'],ref={}))
  assert old['q']==q and old['y']==z['y']
  old['ref'][b]={name:sum(1<<j for j,x in enumerate(z['ret'][name][0]) if not x) for name in ['exact','lowest','violation']}
 assert not ref and len(groups)==378
 root=A/'QARC-032-042';p=root/'clip-v2/scores.npz';params=load(R/'QARC-NEXT-038/contrast.json')
 assert sha(p)==load(R/'QARC-NEXT-038/inference.json')['outputs']
 f=np.load(p);keys={token('old',iid):i for i,iid in enumerate(f['ids'])}
 ax,e=graphs['old601'];assert ax==f['mids'].tolist()
 for z in read(R/'QARC-NEXT-043/positions.jsonl.gz'):
  k=z['key'];i=keys[k];q=z['q'];s=np.rint(expit((f['cos'][i].astype(float)-params['mu'])/params['sigma'])*2**40).astype('int64')*25
  v=groups.setdefault(('043','vit',k),dict(axis='old601',model='vit',group='transfer043',key=k,s=s.tolist(),q=q,y=z['labels'],ref={}))
  v['ref'][z['b']]={name:sum(1<<j for j,x in enumerate(z['methods'][name][0]) if not x) for name in ['exact','lowest','violation']}
 assert len(groups)==459 and all(len(v['ref'])==2 for v in groups.values())
 gz(H/'contracts.gz',groups.values());print(len(groups),len(set(x['key'] for x in groups.values())))
 k='994117f70d3655840a59';v=groups['043','vit',k];i=keys[k];iid=str(f['ids'][i]);rec=load(root/'id-matched-v2'/(iid+'.json'))
 assert rec['exact'] and sha(Path(rec['file']))==rec['sha']
 dump(A/'QARC-044-055/case-local.json',dict(id=iid,receipt=rec,key=k))
 q=v['q'];s=np.array(v['s']);d,parents,depth=paths(ax,e);inc,tab=solve(s,q,ax,e,d)
 a,c,h=d
 def path(u,v):
  if u==v:return [u]
  return min([p+[v] for x in parents[v] if (p:=path(u,x))],key=len,default=[])
 cases=[dict(nodes=[ax[j] for j in path(int(u),int(w))],gap=int(s[w]-s[u]-l*E)) for u,w,l in zip(a,c,h) if s[w]-s[u]>l*E and (u in q or w in q)]
 labels={}
 for p in [A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv',root/'private/oi5human.csv',root/'private/oi7human.csv']:
  labels[p.name]={r['LabelName']:int(float(r['Confidence'])) for r in csv.DictReader(p.open()) if r['ImageID']==iid and r['LabelName'] in [ax[j] for j in q]}
 assert [next(iter(labels.values())).get(ax[j],-1) for j in q]==v['y']
 dump(H/'case.json',dict(key=k,exactA0=True,model='CLIP ViT-B/32 038',mu=params['mu'],sigma=params['sigma'],scale=S,eps=E,tau=T,query=[ax[j] for j in q],cos=f['cos'][i,q].tolist(),scores=(s[q]/S).tolist(),labels=labels,incident=cases,roles=[dict(R=m,release=j,low=l,high=u,nearest=x,displacement=abs(x-int(s[q[j]])) if j>=0 else 0) for (m,j),(l,u,x) in tab.items()],policies=[pick(s,q,ax,inc,tab,b) for b in [0,1]]))
if __name__=='__main__':run()
