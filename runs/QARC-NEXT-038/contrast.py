import sys,numpy as np,csv,json,hashlib,gzip
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R/'QARC-NEXT-039'))
from calibrate import graph,metrics,expit,A,token
def run():
 root=A/'QARC-032-042'
 def read(p,sha):
  assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
  with np.load(p) as f:
   assert f['mids'].tolist()==axis and len(set(f['ids']))==len(f['ids'])
   return f['ids'].tolist(),f['cos'].astype(float)
 axis,e=graph('old601')
 a,x=read(root/'clip-v2/scores.npz',json.loads((H/'inference.json').read_bytes())['outputs'])
 b,y=read(A/'public-rebuild-v1/predictions/vit-full/scores.npz',json.loads((R/'QARC-NEXT-002/evidence/verification.json').read_bytes())['local_artifacts']['predictions/vit-full/scores.npz']['sha256'])
 f,z=read(A/'QARC-NEXT-006/vit-full/scores.npz',json.loads((R/'QARC-NEXT-006/evidence/vit-parameters.json').read_bytes())['score_sha256'])
 z=z[[i not in set(a+b) for i in f]]
 assert len(z)==936
 mu,sd=z.mean(),z.std();shared=set(a)&set(b);assert len(shared)==193
 frozen={Path(r['path']).stem:r['sha256'] for r in csv.DictReader((root/'baseline.csv').open()) if r['scope']=='primary_sample_image'}
 assert set(a)==set(frozen)
 pre={r['ImageID'] for r in csv.DictReader((root/'A0/openimages_sample3000/sample_quota_3000.csv').open())}
 results={'nfit':len(z),'mu':mu,'sigma':sd};sides=[];rec=[]
 for name,ids,v in [('id-matched',a,x),('public-v4',b,y)]:
  p=expit((v-mu)/sd);q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),v.shape),-p),axis=1)[:,:4]
  score=np.rint(p*2**40).astype('int64')*25
  d,k=metrics(score,q,e);assert all(np.array_equal(j,l) for j,l in zip((d,k),metrics(score,q,e,rev=True)))
  idx={i:j for j,i in enumerate(ids)};ix=[idx[i] for i in sorted(shared)]
  sides.append((d[ix],k[ix],q[ix],v[ix]))
  exact=set()
  if name=='id-matched':
   exact={i for i in ids if json.loads((root/'id-matched-v2'/(i+'.json')).read_bytes())['sha']==frozen[i]}
  else:exact={r['ImageID'] for r in csv.DictReader((R/'QARC-NEXT-002/evidence/images.csv').open()) if r['sha256']==frozen.get(r['ImageID'])}
  for j,i in enumerate(ids):rec.append([name,token('old',i),int(i in shared),int(i in exact),int(i in pre),int(d[j]),int(k[j])])
  for sub,sel in [('all',set(ids)),('shared',shared),('nonshared',set(ids)-shared),('exact',exact),('other_bytes',set(ids)-exact),('quota',set(ids)&pre),('off_quota',set(ids)-pre)]:
   m=[idx[i] for i in sel];results[name+'_'+sub]=[len(m),int(d[m].sum()),int(k[m].sum())]
 (d,k,q,x),(dd,kk,qq,y)=sides
 results['shared_changes']=dict(enter=int(sum(d&~dd)),exit=int(sum(dd&~d)),both=int(sum(d&dd)),new=int(sum(k&~kk)),lost=int(sum(kk&~k)),same_set=int((np.sort(q,1)==np.sort(qq,1)).all(1).sum()),cos_mae=float(abs(x-y).mean()))
 with gzip.GzipFile(str(H/'paired.csv.gz'),'wb',mtime=0) as fh:
  fh.write(b'source,key,overlap,exact,first_pass,D,K\n')
  for row in rec:fh.write((','.join(map(str,row))+'\n').encode())
 (H/'contrast.json').write_text(json.dumps(results,indent=2),encoding='utf8');print(results)
if __name__=='__main__':run()
