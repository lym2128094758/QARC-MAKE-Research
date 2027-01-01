from pathlib import Path
import json,os,sys,hashlib,wave,io,collections,time,concurrent.futures
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'QARC-NEXT-010'))
import audio_media as am
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));F=A/'QARC-NEXT-010';D=A/'NEXT081/093/audio';D.mkdir(parents=True,exist_ok=True)
def load(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
def save(p,x):
 b=json.dumps(x,indent=1).encode()
 if p.exists():assert b==p.read_bytes()
 else:p.write_bytes(b)
def main():
 pool=load(F/'audio-pool.json');attempt={p.stem for p in (F/'audio-media').glob('*.json')}
 prev=[r for r in pool['fit']+pool['evaluation'] if r['id'] in attempt]
 authors={r['uploader_group'] for r in prev};titles={r['title_group'] for r in prev}
 known=set();hashes=set()
 for root in [F/'audio-media',A/'QARC-NEXT-004/domain/wav',*(A/'QARC-NEXT-005').glob('audio*/wav-*')]:
  for p in root.glob('*.wav'):
   known.add(p.stem);hashes.add(sha(p.read_bytes()))
   with wave.open(str(p)) as f:hashes.add(sha(f.readframes(f.getnframes())))
 selection=[]
 for x in sorted(pool['fit'],key=lambda x:sha(('NEXT093:audio:'+x['id']).encode())):
  if x['id'] in attempt|known or x['uploader_group'] in authors or x['title_group'] in titles:continue
  assert '/publicdomain/zero/' in x['license']
  authors.add(x['uploader_group']);titles.add(x['title_group']);selection.append(x)
  if len(selection)==load(H/'audio-lock.json')['n_attempts']:break
 save(D/'plan.json',selection)
 save(H/'audio-admission.json',dict(attempted_before=len(attempt),prior_wav_ids=len(known),n=len(selection),lock=sha((H/'audio-lock.json').read_bytes()),plan=sha((D/'plan.json').read_bytes())))
 cat=am.catalog(A/'QARC-NEXT-009-followup/FSD50K.dev_audio.zip.central-directory.bin')
 released={e['key']:e['size'] for e in load(A/'QARC-NEXT-004/external/fsdrecord')['files']}
 names=[f'FSD50K.dev_audio.z{i:02}' for i in range(1,6)]+['FSD50K.dev_audio.zip'];sizes=[released[n] for n in names]
 def get(x):
  i=x['id'];p=D/(i+'.wav');r=D/(i+'.json');events=[]
  if r.exists():return load(r)
  try:
   raw=am.grab(i,cat[i],names,sizes,events)
   with wave.open(io.BytesIO(raw)) as f:
    assert f.getnchannels()==1 and f.getsampwidth()==2 and .3<=f.getnframes()/f.getframerate()<=30.1
    pcm=f.readframes(f.getnframes());assert any(pcm)
   p.write_bytes(raw);z=dict(status='ok',sha=sha(raw),pcm=sha(pcm))
  except Exception as e:z=dict(status='failed',error=type(e).__name__)
  z['http']=[v.get('http') for v in events];save(r,z);return z
 results=[]
 with concurrent.futures.ThreadPoolExecutor(3) as pool:
  for j,z in enumerate(pool.map(get,selection)):
   if z['status']=='ok':
    if z['sha'] in hashes or z['pcm'] in hashes:z['status']='duplicate'
    else:z['status']='admit';hashes.update([z['sha'],z['pcm']])
   z['rank']=j;results.append(z);print(j,z['status'],flush=True)
 save(H/'audio-ledger.json',results)
if __name__=='__main__':main()
