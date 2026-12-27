from pathlib import Path
import json,os,csv,sys,hashlib,collections,itertools
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H));sys.path.insert(0,str(H.parent/'QARC-NEXT-058'))
from recover import D,sha,read,save,targets,images,A,B,P,missing
from rebuild import flags,graph
W=B/'same-id';out=[]
first={r['key']:r for r in read(H/'image-audit.csv')};again={r['key']:r for r in read(H/'image-retry.csv')};assert len(again)==55
def row(key,x,p,kind,earlier,status,reason):
 return dict(key=key,scope=kind,path=x['path'] if kind!='image' else 'work/openimages_sample3000/'+key+'.jpg',expected_bytes=x['size_bytes'],target=x['sha256'],prior=earlier,status=status,found_bytes=p.stat().st_size if p else '',found_sha256=sha(p.read_bytes()) if p else '',detail=reason)
for i,x in sorted(images.items()):
 key=sha(('restore:'+i).encode())[:20];p=D/(i+'.jpg');base=W/(i+'.jpg');before=sha(base.read_bytes())==x['sha256']
 assert before==(key not in first)
 if p.exists():assert sha(p.read_bytes())==x['sha256'] and p.stat().st_size==int(x['size_bytes'])
 ok=before or p.exists();desc='038 exact' if before else 'historical original URL' if p.exists() else 'metadata URL different, see image-audit and image-retry'
 out.append(row(key,x,p if p.exists() else base,'image','EXACT_BYTES' if before else 'ID_MATCHED_RECONSTRUCTION','EXACT_BYTES' if ok else 'ID_MATCHED_RECONSTRUCTION',desc))
for name,x in targets.items():
 choices=[P/'A0/papers'/name,P/'A0/openimages_sample3000'/name,D/name,W/name]
 p=next((p for p in choices if p.is_file()),None);s='MISSING';detail='no file'
 if p:
  if sha(p.read_bytes())==x['sha256']:s='EXACT_BYTES';detail='prefix with truncated last row' if p.stat().st_size in [8172130,7012717] else 'A0 digest'
  else:s='ID_MATCHED_RECONSTRUCTION';detail='same IDs, 2825 original bytes; derived using upstream scripts'
 elif name=='selected_3000.csv':s='PARTIAL_RECOVERY';detail='selection, rank and stratum recoverable; status bits not observed'
 out.append(row(name,x,p,'other','MISSING' if name in missing else 'EXACT_BYTES',s,detail))
assert len(out)==3024;save(H/'inventory.csv',out)
print('asset scope, status',collections.Counter((z['scope'],z['status']) for z in out))
ids,axis,edges,dist,a,b,d=graph();audit={};trans=[]
clean=np.load(W/'scores601_crossfit_1000.npz')['cos'];perm=np.random.default_rng(2027).permutation(3000)
for f in sorted(W.glob('*.npz')):
 z=np.load(f);s=z['scores'];c=z['cos'];assert z['ids'].tolist()==ids and z['mids'].tolist()==axis and np.isfinite(s).all() and np.isfinite(c).all()
 ref=c if c.ndim==2 else clean;err=0.;folds=[]
 for j in range(5):
  te=perm[j::5];tr=np.setdiff1d(perm,te);mu=float(ref[tr].mean());sd=float(ref[tr].std());folds.append((mu,sd))
  delta=1/(1+np.exp(-(c[...,te,:]-mu)/sd))-s[...,te,:]
  err=max(err,float(abs(delta).max()))
 assert err<1e-6
 audit[f.name]=dict(sha=sha(f.read_bytes()),arrays={k:[list(z[k].shape),str(z[k].dtype)] for k in z.files},range=[float(s.min()),float(s.max())],cos_range=[float(c.min()),float(c.max())],order=sha(z['ids'].tobytes()),mids=sha(z['mids'].tobytes()),folds=folds,seed=2027,max_error=err,comparison='regenerated arrays checked against own clean folds, no frozen numerical reference')
 if s.ndim!=2:continue
 patch=np.load(B/'updated'/('updated-'+f.name));assert np.array_equal(patch['ids'],z['ids'])
 changed=np.array([(D/(i+'.jpg')).exists() for i in ids]);assert np.array_equal(c[~changed],patch['cos'][~changed])
 for t in (15,20,30):
  states=[flags(y,np.argsort(-y,axis=1)[:,:4],a,b,d,t) for y in [s,patch['scores']]]
  (m,k,k2,_),(mm,kk,kk2,_)=states
  trans.append(dict(file=f.name,t=t,initialD=sum(m),updatedD=sum(mm),initialK=sum(k),updatedK=sum(kk),changed_images=sum(changed),entered=sum(~m&mm),left=sum(m&~mm),gain=sum(kk&~k),lost=sum(k&~kk),indirect_flips=sum((kk!=k)&~changed),updated_free=sum(kk2),prior_free=sum(k2)))
save(H/'byte-sensitivity.csv',trans)
(H/'npz.json').write_text(json.dumps(audit,indent=1));print('verified regenerated NPZ',len(audit),'max error',max(v['max_error'] for v in audit.values()))
