"""Compare nearest event neighbors, assess recording overlap, cache only fingerprints locally."""
from pathlib import Path
import sys,io,hashlib,time,tarfile,csv,collections,itertools,json,os
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'QARC-NEXT-053/audio')]
from devices import A,B,read,write,table,sha,reconstruct,recompute,O
import numpy as np
from scipy.spatial.distance import cdist
from scipy.signal import correlate
from singapore import flacs,sf_digest
sys.path.insert(0,str(A/'deps'))
import soundfile as sf
def scan():
 t=time.monotonic()
 arr,x,f=reconstruct();out=recompute(f)
 positives=np.where(np.any(np.array(list(out.values()))==2,axis=0))[0]
 assert len(positives)==15
 # Distances are diagnostic only; no labels or parameters are changed.
 x=(x-x.mean(0))/np.maximum(x.std(0),1e-12)
 dist=cdist(x[positives],x);pairs={}
 for i,d in zip(positives,dist):
  d[i]=np.inf
  for criterion,eligible in [('same',f==f[i]),('other',f!=f[i])]:
   j=int(np.argmin(np.where(eligible,d,np.inf)))
   pairs[int(i),j]=[criterion,float(d[j])]
  for j in range(len(arr)):
   if j!=i and f[j]==f[i] and (abs((arr[j][2]-arr[i][2]).total_seconds())<=300 or j in positives):
    pairs.setdefault((int(i),j),['time',float(d[j])])
 required={arr[i][0]:i for i in set(sum(pairs,()))}
 print('selected',len(required),len(pairs),flush=True)
 wave={};raw=set();pcm=set();first=set();buckets=collections.defaultdict(set)
 def visit(blob,source,ident):
  dig,s=sf_digest(blob,sf)
  raw.add(dig[0]);pcm.add(dig[1]);first.add(dig[2])
  # Gold-standard same nonoverlapping 2s clip at 8 kHz; not shift invariant.
  w=np.clip(np.rint(s*32768),-32768,32767).astype('<i2')
  for i in range(0,len(w)-15999,16000):
   part=w[i:i+16000]
   buckets[sha(part.tobytes())].add((source,ident))
  return s
 root=A.parents[1];F=root/'QARC-NEXT-010'
 info=read(F/'audio-admitted-local.json')
 for i,r in enumerate(info['fit']+info['eval']):
  blob=(F/'audio-media'/(r['id']+'.wav')).read_bytes();assert sha(blob)==r['sha256'];visit(blob,'F',i)
 p=root/'QARC-NEXT-004/external/sonyc-annotations.csv'
 assert hashlib.md5(p.read_bytes()).hexdigest()=='70b507b15bb4cfcce4870925302f276b'
 with p.open(encoding='utf8') as m:
  allowed={r['audio_filename'] for r in csv.DictReader(m) if r['split'] in ('train','validate')}
 with tarfile.open(root/'QARC-032-042/audio/audio-0.tar.gz','r|gz') as z:
  ny=0
  for e in z:
   if Path(e.name).name in allowed:
    visit(z.extractfile(e).read(),'N',ny);ny+=1
 assert ny==973
 print('prior done',round(time.monotonic()-t,2),flush=True)
 index={z[0]:i for i,z in enumerate(arr)}
 count=0
 for key,blob in flacs(A):
  h=sha(key.encode())
  if h not in index:continue
  s=visit(blob,'S',index[h])
  if h in required:wave[required[h]]=s.astype(float)
  count+=1
  if count%1000==0:print(count,round(time.monotonic()-t,2),flush=True)
 assert count==6544 and len(wave)==len(required)
 hist=collections.Counter(''.join(sorted(set(v for v,i in bucket))) for bucket in buckets.values() if len(bucket)>1)
 rec=dict(source_counts=dict(F=319,N=ny,S=count),two_second_digests=len(buckets),multiple_record_digests=dict(hist),total_unique_file=len(raw),total_unique_pcm=len(pcm),total_unique_mono=len(first))
 local=dict(raw=sorted(raw),pcm=sorted(pcm),mono=sorted(first),windows=sorted(buckets))
 (B/'prior-hashes.json').write_bytes(json.dumps(local).encode())
 rec['prior_hash']=sha((B/'prior-hashes.json').read_bytes())
 rows=[]
 for (i,j),(criterion,d) in pairs.items():
  a,b=wave[i],wave[j];a=a-a.mean();b=b-b.mean()
  assert len(a)==len(b)==80000
  z=correlate(a,b,mode='full',method='fft')
  lag=np.arange(-4000,4001)
  C=lambda x:np.r_[0,np.cumsum(x*x)]
  ac=C(a);bc=C(b)
  norm=np.sqrt((ac[len(a)+np.minimum(lag,0)]-ac[np.maximum(lag,0)])*(bc[len(b)-np.maximum(lag,0)]-bc[np.maximum(-lag,0)]))
  r=np.abs(z[lag+len(b)-1])/np.maximum(norm,1.e-16)
  rows.append(dict(fold=int(f[i]),idx=int((f[:i]==f[i]).sum()),kind=criterion,other_device=int(f[j]!=f[i]),another_event=int(j in positives),dt_seconds=int(abs((arr[i][2]-arr[j][2]).total_seconds())) if f[i]==f[j] else None,feature_distance=round(d,7),peak_abs_corr=round(float(r.max()),7),lag_samples=int(lag[np.argmax(r)])))
 table('neighbors.csv',rows)
 rec.update(pairs=len(rows),origins=len(positives),waveforms=len(wave),max_corr=max(r['peak_abs_corr'] for r in rows),above_095=sum(r['peak_abs_corr']>=.95 for r in rows))
 write('acoustic-check.json',rec)
 print('PASS',rec,round(time.monotonic()-t,2))
if __name__=='__main__':scan()
