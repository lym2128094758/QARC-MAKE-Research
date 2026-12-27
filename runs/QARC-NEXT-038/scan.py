"""Scope: named QARC trees, no unrelated user files, no official test paths."""
import os,sys,subprocess,csv,json,hashlib,zipfile,time,collections,urllib.request
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1];A=Path(sys.argv[1]);C=Path(sys.argv[2])
manifest=list(csv.DictReader((A/'baseline.csv').open()))
targets={Path(x['path']).name:x for x in manifest if x['scope'] in ['input','primary_sample_metadata_or_output']}
start=time.time();seen=set();rows=[];errors=collections.Counter();inventory={};archives=0
def inspect(src,name,content):
 tgt=targets[name];digest=hashlib.sha256(content).hexdigest();details={};status='exact' if digest==tgt['sha256'] else 'different'
 if name.endswith('.csv'):
  try:
   data=list(csv.reader(content.decode('utf-8-sig').splitlines()));head=data[0]
   details['lines']=len(data);details['incomplete']=sum(len(x)!=len(head) for x in data)
   if 'ImageID' in head:
    ids=[r[head.index('ImageID')] for r in data[1:] if r];details.update(unique=len(set(ids)),repeats=len(ids)-len(set(ids)),order=hashlib.sha256(','.join(ids).encode()).hexdigest())
   if status!='exact' and any(hashlib.sha256(v).hexdigest()==tgt['sha256'] for v in (content.replace(b'\r\n',b'\n'),content.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))):status='equivalent_line_endings'
  except Exception as e:errors[str(type(e))]+=1
 if name.endswith('.npz'):
  import io
  with np.load(io.BytesIO(content),allow_pickle=False) as f:
   for k in f.files:
    try:
     v=f[k];details[k]=v.shape
     if k.lower() in ('ids','image_ids','mids','classes'):details[k+'_sha']=hashlib.sha256(v.tobytes()).hexdigest();details[k+'_unique']=len(set(v.tolist()))
    except ValueError:details[k]='object dtype not loaded'
 if name.endswith('.json'):
  try:details['top_count']=len(json.loads(content))
  except Exception:errors['json']+=1
 rows.append([name,src,status,len(content),digest,json.dumps(details)])
def excluded(s):
 s=s.lower().replace('\\','/')
 return any(x in s for x in ('qarc-next-007/','qarc-next-007\\','casm_legacy','/test/','per-image','/test-'))
roots=[C,Path('E:/QCRA'),R,A.parent]
for d in [Path('D:/gpt/outputs'),Path('D:/gpt/projects'),Path.home()/'Downloads']:
 if d.exists():roots.extend(p for p in d.iterdir() if p.is_dir() and p.name.lower().startswith(('qarc','casm','make-e-l0')))
def archive(p):
 global archives
 try:
  with zipfile.ZipFile(p) as z:
   archives+=1
   for n in z.namelist():
    if Path(n).name in targets and not excluded(n) and z.getinfo(n).file_size<100000000:inspect('zip-'+str(archives),Path(n).name,z.read(n))
 except Exception as e:errors[type(e).__name__]+=1
for j,path in enumerate(roots):
 for root,dirs,files in os.walk(path,followlinks=False):
  dirs[:]=[x for x in dirs if x not in ('.git','venv','.venv','site-packages','__pycache__','node_modules','pip-cache','images','media','id-matched-v1','id-matched-v2','history','official-test','QARC-NEXT-007') and not excluded(root+'/'+x+'/') and not os.path.islink(Path(root)/x)]
  for f in files:
   p=Path(root)/f
   if (f not in targets and not f.lower().endswith('.zip')) or excluded(str(p)) or p in seen:continue
   seen.add(p)
   try:
    if f in targets:inspect('research-root-'+str(j)+'/'+p.parent.name,f,p.read_bytes())
    else:archive(p)
   except Exception as e:errors[type(e).__name__]+=1
for d in [Path.home()/'Downloads',*map(Path,sys.argv[3:])]:
 if d.is_dir():
  for pattern in ['QARC*.zip','CASM*.zip','MAKE*.zip']:
   for p in d.glob(pattern):archive(p)
for j,(repo,name) in enumerate([(C,'Deep-FlowQuiet/CASM'),(R,'lym2128094758/QARC-MAKE-Research')]):
 def git(*a):return subprocess.check_output(['git','-C',repo,*a],stderr=subprocess.PIPE)
 found=0
 for line in git('rev-list','--objects','--all').decode(errors='replace').splitlines():
  oid,_,path=line.partition(' ');base=Path(path).name
  if base in targets and not excluded(path) and git('cat-file','-t',oid).strip()==b'blob':
   inspect('git-'+str(j)+'/'+oid,base,git('cat-file','blob',oid));found+=1
 try:lfs=sum(Path(x).name in targets for x in git('lfs','ls-files','--all','-n').decode().splitlines())
 except Exception:lfs='unavailable'
 try:
  with urllib.request.urlopen('https://api.github.com/repos/'+name+'/releases?per_page=100',timeout=18) as resp:v=json.load(resp)
  releases=[len(v),sum(a['name'] in targets for r in v for a in r['assets'])]
 except Exception as e:releases=type(e).__name__+' '+str(getattr(e,'code',''))
 inventory[name]=dict(git_candidates=found,lfs=lfs,releases=releases,branches=len(git('branch','-a').splitlines()))
for f in targets:
 if not any(x[0]==f for x in rows):rows.append([f,'none','missing','','',''])
with (H/'scan.csv').open('w',newline='',encoding='utf8') as o:
 w=csv.writer(o);w.writerow(['asset','source','status','length','sha256','details','expected']);w.writerows([r+[targets[r[0]]['sha256']] for r in rows])
inventory.update(archives=archives,roots=len(roots),errors=errors,elapsed=time.time()-start,targets=len(targets),matches=sorted({r[0] for r in rows if r[2]=='exact'}))
print(inventory);(H/'scan.json').write_text(json.dumps(inventory,indent=2),encoding='utf8')
