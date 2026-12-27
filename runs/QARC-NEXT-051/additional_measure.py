"""Native vs standardized scoring, independent upper/lower propagation, policy and action evaluation."""
from pathlib import Path
import sys,os,time
W=Path(__file__).resolve().parent;sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.special import expit
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-044-055'
def run(m):
 start=time.time();graphs=load(H/'graphs.json');y=collections.defaultdict(dict)
 for v in csv.DictReader((A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv').open()):y[v['ImageID']][v['LabelName']]=int(v['Confidence'])
 coco=load(B/'coco-labels.json');rows=[];events=[];summary=[];est=[];audit={}
 for ds in (['oi'] if m=='oidv2' else ['oi','coco']):
  axis='common' if m=='oidv2' else 'coco' if ds=='coco' else 'old601'
  ax,e=graphs[axis];path,_,_=paths(ax,e);a,c,h=path
  src=B/ds/m/'matrix.npz';f=np.load(src);assert ax==f['axis'].tolist()
  v=np.load(B/ds/'score/matrix.npz');sel=v['group']=='A'
  assert f['ids'].tolist()==v['ids'][sel].tolist()
  ref=v['cos'][sel][:,[v['axis'].tolist().index(j) for j in ax]]
  raw=f['raw'].astype(float)
  if m=='oidv2':
   fit=A/'QARC-NEXT-010/resnet-fit';assert sha(fit/'scores.npz')==load(fit/'summary.json')['sha256']
   z=np.load(fit/'scores.npz');ix=[z['mids'].tolist().index(j) for j in ax]
   assert not set(z['ids'].tolist())&set(f['ids'].tolist())
   ar=z['logits'][:,ix].astype(float);mu,sd=ar.mean(),ar.std();scale=1;bias=0
  else:
   p=load(R/'QARC-NEXT-006/evidence/siglip-parameters.json')['parameters']['standardized'] if ds=='oi' else load(A/'QARC-NEXT-010/coco-siglip-fit/parameters.json')
   mu,sd=p['center'],p['scale']
   spec=load(src.parent/'params.json');scale,bias=spec['scale'],spec['bias']
  audit[ds]=dict(mu=mu,sd=sd,scale=scale,bias=bias,sha=sha(src))
  def query(x):return np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),x.shape),-x),axis=1)[:,:4]
  for cal in ['native','z']:
   s=np.rint(expit(raw*scale+bias if cal=='native' else (raw-mu)/sd)*2**40).astype('int64')*25
   for family,q in [('own',query(s)),('fixed',query(ref))]:
    D=[];K=[];current=[]
    for j in range(0,len(s),512):
     x=s[j:j+512];t=q[j:j+512];ii=np.arange(len(x))
     def check(l,reverse):
      lo=np.maximum(x-T,0);hi=np.minimum(x+T,S)
      if l>=0:
       v=(ii[:,None],t);lo[v]=hi[v]=x[v];v=(ii,t[:,l]);lo[v]=0;hi[v]=S
      if reverse:
       for u,w in reversed(e):lo[:,u]=np.maximum(lo[:,u],lo[:,w]-E)
      else:
       for u,w in e:hi[:,w]=np.minimum(hi[:,w],hi[:,u]+E)
      return np.all(lo<=hi,axis=1)
     mat=np.stack([check(l,True) for l in range(-1,4)])
     assert np.array_equal(mat,np.stack([check(l,False) for l in range(-1,4)]))
     assert np.array_equal(mat[0],(x[:,c]-x[:,a]-h*E).max(1)<=2*T)
     D.extend(mat[0].tolist());K.extend((mat[0]&~mat[1:].any(0)).tolist())
    for i,iid in enumerate(f['ids']):
     key=hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
     rows.append([ds,key,cal,family,D[i],K[i]])
     if not K[i]:continue
     t=q[i].tolist();inc,tab=solve(s[i],t,ax,e,path);policy=pick(s[i],t,ax,inc,tab,1);assert policy['r']>0
     truth=[y[iid].get(ax[u],-1) if ds=='oi' else 1 if ax[u].startswith('leaf:') and int(ax[u][5:]) in coco[iid] else -1 for u in t]
     item=dict(ds=ds,key=key,cal=cal,family=family,q=t,y=truth,axis=axis,s=s[i].tolist(),**policy)
     current.append(item);events.append(item)
    cell=dict(ds=ds,model=m,cal=cal,family=family,N=len(s),D=sum(D),K=sum(K),multi=sum(len(z['opt'])>1 for z in current))
    print(cell,flush=True);summary.append(cell)
    for method in ['exact','score','gap','regret','lowest','violation']:
     diff=[];change=[];withdraw=[]
     for z in current:
      mask=z['act'][method];orig=z['act']['exact'];change.append(mask!=orig);withdraw.append(mask.bit_count())
      costs=[((w^mask).bit_count()-(w^orig).bit_count())/4 for w in range(16) if all(t<0 or (w>>l&1)!=t for l,t in enumerate(z['y']))]
      diff.append([min(costs),max(costs)])
     est.append(dict(**cell,method=method,different=sum(change),withdraw=np.mean(withdraw) if diff else None,lo=np.mean(diff,0)[0] if diff else None,hi=np.mean(diff,0)[1] if diff else None,wins=sum(v<0 for u,v in diff),losses=sum(u>0 for u,v in diff)))
 gz(W/(m+'-flow.gz'),rows);gz(W/(m+'-events.gz'),events);write(W/(m+'-cells.csv'),summary);write(W/(m+'-bounds.csv'),est);dump(W/(m+'-audit.json'),audit);print('elapsed',time.time()-start)
if __name__=='__main__':run(sys.argv[1])
