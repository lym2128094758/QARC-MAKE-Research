"""Site-disjoint real soundscape assessment. No access to historical test rows."""
from pathlib import Path
import sys,time,zipfile,hashlib,json,io,gzip,math,collections,os,shutil
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly
from preregister import cohort,B,A,sha
if not __debug__:raise RuntimeError()
def submit(n,raw):
 p=H/n
 if p.exists() and p.read_bytes()!=raw:raise ValueError('different existing output: '+n)
 if not p.exists():
  temp=p.with_suffix(p.suffix+'.tmp');temp.write_bytes(raw);temp.replace(p)
def jsonbytes(data):return (json.dumps(data,indent=1,allow_nan=False)+'\n').encode()
def md5(p):
 with p.open('rb') as g:return hashlib.file_digest(g,'md5').hexdigest()
def cache(lock,rows):
 sys.path.insert(0,str(A/'QARC-044-055/audio/deps'))
 import soundfile as sf
 p=B/'annotated_recordings.zip';x=B/'prior-hashes.json'
 assert sha(x.read_bytes())==json.loads((H/'acoustic-check.json').read_bytes())['prior_hash']
 prior={k:set(v) for k,v in json.loads(x.read_bytes()).items()}
 assert ['md5:'+md5(p),p.stat().st_size]==lock['files'][p.name]
 assert shutil.disk_usage(B).free>4*2**30
 print('verified media and prior fingerprints',flush=True)
 checks={k:set() for k in prior};within=0;silent=0;X=[]
 folder=B/('avian-'+sha((H/'avian-lock.json').read_bytes()+Path(__file__).read_bytes())[:16])
 folder.mkdir(exist_ok=True)
 with zipfile.ZipFile(p) as z:
  names={Path(n).name:n for n in z.namelist() if n.lower().endswith('.wav') and not Path(n).name.startswith('._')}
  assert set(rows)<=set(names)
  print('wav members',len(names),'eligible',len(rows),flush=True)
  sample_rates=collections.Counter()
  for i,n in enumerate(rows):
   path=folder/(str(i)+'.npz')
   blob=z.read(names[n]);key=sha(blob)
   if not path.exists():
    wave,sr=sf.read(io.BytesIO(blob),dtype='int16',always_2d=True)
    assert wave.shape[0]>=300*sr
    pcm=sha(wave.astype('<i2',copy=False).tobytes());g=math.gcd(8000,sr)
    mono=resample_poly(wave.astype('f').mean(1)/32768,8000//g,sr//g)
    q=np.clip(np.rint(mono*32768),-32768,32767).astype('<i2')
    fingerprints=[sha(v.tobytes()) for v in q[:2400000].reshape(150,16000)]
    clips=mono[:2400000].reshape(150,16000)
    # Do not run sliding windows across label boundaries.
    slices=np.lib.stride_tricks.sliding_window_view(clips,256,axis=1)[:,::128,:]
    pwr=np.abs(rfft(slices*np.hanning(256).astype('f'),axis=2))[:,:,1:]**2
    logp=np.log1p(1e4*np.stack([v.mean(2) for v in np.array_split(pwr,20,axis=2)],axis=2))
    features=np.concatenate([logp.mean(axis=1),logp.std(axis=1)],axis=1)
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,raw=key,pcm=pcm,mono=sha(q.tobytes()),windows=fingerprints,features=features,sr=sr,extra=len(mono)-2400000)
    tmp.replace(path)
   with np.load(path) as data:
    assert data['raw'].item()==key and data['features'].shape==(150,40)
    sample_rates[str(data['sr'].item())+':trailing8k='+str(data['extra'].item())]+=1
    for k in checks:
     keys=set(data[k].tolist()) if k=='windows' else {data[k].item()}
     if k=='windows':
      within+=150-len(keys)
      silent+=data[k].tolist().count(sha(bytes(32000)))
     if keys&prior[k] or keys&checks[k]:raise ValueError('exact repeated '+k+' between sources or sites: '+str(i))
     checks[k].update(keys)
    X.append(data['features'].astype(float))
   if i%20==0:print(i,round(time.monotonic()-tic,2),flush=True)
 X=np.vstack(X);assert np.isfinite(X).all()
 record=dict(md5=lock['files'][p.name][0],archive_wavs=len(names),sites=len(rows),windows=len(X),within_site_repeated_windows=within,silent_windows=silent,
  unique_digest_counts={k:len(v) for k,v in checks.items()},prior_digest_counts={k:len(v) for k,v in prior.items()},prior_matches=0,between_site_matches=0,
  sample_rates=sample_rates,features_sha=sha(X.astype('<f8').tobytes()),soundfile=sf.__version__,numpy=np.__version__,code=sha(Path(__file__).read_bytes()),lock=sha((H/'avian-lock.json').read_bytes()))
 submit('avian-admission.json',jsonbytes(record));return X
def fit():
 lock,rows,y,idx,folds=cohort()
 assert json.loads((H/'avian-lock.json').read_bytes())==json.loads(json.dumps(lock))
 X=cache(lock,rows);site=np.arange(len(folds))//150;outputs=[];reports=[]
 for item in lock['folds']:
  j=item['fold'];tr=folds!=j;te=~tr
  assert not (set(site[tr])&set(site[te]))
  cols=sorted(set(sum(item['graph'],())));Y=y[:,[idx[k] for k in cols]].astype(float)
  base=X[tr].mean(0);std=np.maximum(X[tr].std(0),1e-12)
  x=(X-base)/std;target=Y[tr].mean(0);center=x[tr].mean(0)
  design=x[tr]-center
  coef=np.linalg.solve(design.T@design+np.eye(40),design.T@(Y[tr]-target))
  pred=(x[te]-center)@coef+target
  # Independent SVD cross-check of every score.
  u,s,vt=np.linalg.svd(design,full_matrices=False)
  alt=(x[te]-center)@(vt.T@((s/(1+s*s))[:,None]*(u.T@(Y[tr]-target))))+target
  err=float(abs(alt-pred).max());assert err<1.e-9
  fixed=np.rint(np.clip(pred,0,1)*2**40).astype(np.int64)*25
  # Empirical informativeness vs training frequencies, including all clipped predictions.
  test=Y[te]
  reports.append(dict(fold=j,svd_error=err,clipped=int(((pred<0)|(pred>1)).sum()),total=int(pred.size),mean_squared_error=float(np.mean((np.clip(pred,0,1)-test)**2)),constant_mse=float(np.mean((target-test)**2)),train_sites=len(set(site[tr])),evaluation_sites=len(set(site[te]))))
  outputs.append(dict(fold=j,axis=cols,scores=fixed.tolist()))
  print(j,reports[-1],round(time.monotonic()-tic,2),flush=True)
 submit('avian-fit.json',jsonbytes(reports))
 with (B/'temp-output.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=4) as z:
   for item in outputs:z.write((json.dumps(item,separators=(',',':'))+'\n').encode())
 submit('avian-scores.gz',(B/'temp-output.gz').read_bytes())
 print('PASS score',round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
 tic=time.monotonic()
 if '--wait' in sys.argv:
  p=B/'annotated_recordings.zip'
  for i in range(750):
   if p.exists() and p.stat().st_size==1829638909:break
   (B/'waiting.txt').write_text(f'{time.ctime()} media size={p.stat().st_size if p.exists() else 0}\n')
   time.sleep(5)
  else:raise TimeoutError('restart get.py, then avian.py')
  tic=time.monotonic()
 fit()
