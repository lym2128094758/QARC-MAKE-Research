"""Named project roots only. No test data, no unmapped orphan content, no Git maintenance."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,os,re,io,zipfile,tarfile,subprocess,time,sys,stat
H=Path(__file__).resolve().parent;R=H.parents[2];A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));D=A/'QARC-056-065/search';D.mkdir(exist_ok=True,parents=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8');q.replace(p)
manifest=read(A/'QARC-032-042/baseline.csv')
missing={x['asset'] for x in read(R/'runs/QARC-NEXT-038/scan.csv') if x['status']=='missing'}
targets={Path(x['path']).name:(int(x['size_bytes']),x['sha256']) for x in manifest if Path(x['path']).name in missing}
first=read(H.parent/'image-audit.csv')
images={x['target_sha']:x['key'] for x in first}
assert len(targets)==17 and len(images)==175
targets.update({Path(x['path']).name:(int(x['size_bytes']),x['sha256']) for x in manifest if x['sha256'] in images})
assert len(targets)==192
sizes=defaultdict(list);digest={}
for name,(length,h) in targets.items():
 sizes[length].append(name);digest[h]=name
def mask(n):return images.get(targets[n][1],n)
def forbidden(s):
 v=str(s).casefold().replace('\\','/')
 return bool(re.search(r'(?:^|/)(?:qarc[-_]next[-_]0*7(?!b)|next[-_]0*7(?!b)|0*7[/_-]|official[-_]?test|test[./_-]|test$|testset|frozen-test|openimages-test|oi-test|test2017|qarc-056-065|qarc-next-05[6-9]|qarc-next-06[0-5]|casm_legacy|[^/]*next-007(?!b))',v))
def skip(p):
 if p.is_symlink():return True
 attrs=getattr(p.lstat(),'st_file_attributes',0)
 return bool(attrs & (0x400|0x1000|0x40000|0x400000))
def archive(n):return str(n).lower().endswith(('.zip','.7z','.tar','.tgz','.tar.gz','.tar.xz','.tar.bz2','.rar'))
def named(s):return bool(re.search('qarc|qcra|casm|make[-_ ]?(e[-_]l0|v2)|openimages_sample3000',s,re.I))
c=Counter();err=Counter();events=[];per=defaultdict(Counter);results=[];archives=[];gitrec=[];seen=set();seen_z=set();knownrepos=set();tic=time.monotonic()
def report():dump(H/'scan.json',dict(seconds=round(time.monotonic()-tic,3),missing_before_057=17,images_before_057=175,counts=c,errors=err,roots=results,archive_counts=Counter(x['type'] for x in archives),repositories=gitrec,found=events))
def check(tag,file,n,source,op):
 c[tag+'_inspected']+=1;v=Path(file).name
 if n not in sizes and v not in targets:return
 for name in sizes[n]:per[name][tag+'_size']+=1
 if v in targets:per[v][tag+'_name']+=1
 if n not in sizes:return
 c[tag+'_size_hit']+=1
 try:
  b=op()
  if len(b)!=n:raise ValueError('wrong bytes')
  h=sha(b);c[tag+'_hashed']+=1
  if h in digest:
   hit=digest[h];per[hit]['exact']+=1
   (D/(h+'.matched')).write_bytes(b)
   events.append(dict(source=tag,target=mask(hit),size=n,sha256=h,renamed=v!=hit))
   with (D/'private-hits.jsonl').open('a',encoding='utf8') as f:print(json.dumps([source,file,h],ensure_ascii=False),file=f)
 except Exception as e:err[tag+'/'+type(e).__name__]+=1
def inspect_archive(path,stream,source,level=0):
 stem=Path(path).name.lower()
 if forbidden(path) or level>3:return
 try:
  isfile=isinstance(stream,Path)
  if isfile:
   sz=stream.stat().st_size
   with stream.open('rb') as f:a=f.read(65536);f.seek(max(0,sz-65536));b=f.read()
   key=(sz,sha(a+b))
  else:key=(len(stream),sha(stream[:65536]+stream[-65536:]))
  if key in seen_z:c['archive_identical_ends']+=1;return
  seen_z.add(key)
  origin=stream if isfile else io.BytesIO(stream)
  def examine(n,l,fn):
   if forbidden(n):c['excluded_members']+=1;return
   check('archive',n,l,source,fn)
   if archive(n) and l<100000000 and level<3:inspect_archive(n,fn(),source+'::'+n,level+1)
  if stem.endswith('.zip'):
   with zipfile.ZipFile(origin) as z:
    archives.append(dict(type='zip',size=key[0],index=key[1],members=len(z.filelist),depth=level))
    for x in z.infolist():
     if x.is_dir():continue
     examine(x.filename,x.file_size,lambda:z.read(x))
  elif stem.endswith(('.rar','.7z')):
   if not isfile:err['nested_7z_rar']+=1;return
   res=subprocess.run(['tar.exe','-tvf',str(origin)],stdout=subprocess.PIPE,stderr=subprocess.PIPE);assert res.returncode==0
   lines=res.stdout.decode('utf8',errors='replace').splitlines()
   archives.append(dict(type=Path(stem).suffix,size=key[0],index=key[1],members=len(lines),depth=level))
   for line in lines:
    r=line.split(maxsplit=8)
    if len(r)<9 or not line.startswith('-'):continue
    n=r[8];examine(n,int(r[4]),lambda:subprocess.check_output(['tar.exe','-xOf',str(origin),n],stderr=subprocess.PIPE))
  else:
   handle=tarfile.open(str(origin),'r:*') if isfile else tarfile.open(fileobj=origin,mode='r:*')
   with handle as z:
    k=0
    for x in z:
     k+=1
     if x.isfile():examine(x.name,x.size,lambda:z.extractfile(x).read())
    archives.append(dict(type='tar',size=key[0],index=key[1],members=k,depth=level))
 except Exception as e:
  err['archive/'+type(e).__name__]+=1
  with (D/'private-errors.jsonl').open('a',encoding='utf8') as f:print(json.dumps([str(path),type(e).__name__]),file=f)
def disk(p,tag):
 if forbidden(p) or p in seen:return
 seen.add(p)
 try:
  if skip(p):c['skipped_links']+=1;return
  n=p.stat().st_size
  check(tag,str(p),n,str(p),p.read_bytes)
  if archive(p):inspect_archive(p,p,str(p))
 except Exception as e:err['disk/'+type(e).__name__]+=1
def walk(directory,label):
 if not directory.exists() or forbidden(directory) or skip(directory):return
 before=c.copy()
 if directory.is_file():disk(directory,'disk')
 else:
  for p,dirs,files in os.walk(directory,followlinks=False,onerror=lambda e:err.update(['walk/'+type(e).__name__])):
   root=Path(p)
   if '.git' in dirs or '.git' in files:knownrepos.add(root)
   dirs[:]=[v for v in dirs if v.lower() not in ('.git','.venv','venv','lib','site-packages','__pycache__','node_modules','pip-cache','casm_legacy','wandb','.cache','official-test','test','test2017','.idea') and not forbidden(root/v) and not skip(root/v)]
   for n in files:
    if n!='.git':disk(root/n,'disk')
 results.append(dict(label=label,activity=c-before))
 print('root',label,dict(c-before),round(time.monotonic()-tic,2),flush=True);report()
def git_scan(repo,label):
 def git(*args,data=None):
  return subprocess.check_output(['git','--no-optional-locks','-C',str(repo),*args],input=data,env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0'),stderr=subprocess.PIPE)
 try:
  base=Path(git('rev-parse','--path-format=absolute','--git-common-dir').decode().strip())
  if base in done:return
  done.add(base)
  url=git('remote','get-url','origin').decode().strip().lower()
  if not any(name in url for name in ('deep-flowquiet/casm','lym2128094758/qarc-make-research')):return
  upstream='deep-flowquiet' in url
  info=dict(repo='upstream' if upstream else 'research',key=label,head=git('rev-parse','HEAD').decode().strip(),refs=len(git('for-each-ref','--format=%(refname)').splitlines()))
  gitrec.append(info)
  raw=git('rev-list','--all','--reflog','--objects','--missing=print').decode(errors='replace').splitlines()
  objects={}
  for x in raw:
   oid,_,name=x.partition(' ')
   if not name or forbidden(name):continue
   if upstream and not(named(name) or Path(name).name in targets):continue
   if name.startswith('runs/QARC-NEXT-056/'):continue
   objects[oid]=name
  info['mapped']=len(objects)
  meta=git('cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)',data=''.join(k+'\n' for k in objects).encode()).decode().splitlines()
  eligible=blobs=unavailable=0
  for x in meta:
   a=x.split()
   if len(a)<3:unavailable+=1;continue
   oid,kind,sz=a
   if kind!='blob':continue
   blobs+=1;name=objects[oid];n=int(sz);fn=lambda:git('cat-file','blob',oid)
   if n in sizes:eligible+=1
   check('git',name,n,oid,fn)
   if archive(name) and n<200000000:inspect_archive(name,fn(),oid)
  info.update(blobs=blobs,eligible=eligible,missing_promisor=unavailable)
  lfs=base/'lfs/objects'
  info['lfs_metadata']=len(git('lfs','ls-files','--all','-n').splitlines())
  info['lfs_on_disk']=0;info['lfs_exact_name']=0
  if lfs.is_dir():
   for p in lfs.glob('*/*/*'):
    if not p.is_file() or skip(p):continue
    info['lfs_on_disk']+=1
    if p.name in digest:
     info['lfs_exact_name']+=1;check('lfs',digest[p.name],p.stat().st_size,p.name,p.read_bytes)
  print('git',info,flush=True)
 except Exception as e:err['git/'+type(e).__name__]+=1
def start():
 roots=[(Path('E:/CASM/paper-MAKE-E-L0'),'upstream-mainline'),(Path('E:/QCRA'),'research-deliveries'),(R,'research'),(A,'assets')]
 knownrepos.add(Path('E:/CASM'))
 for parent,tag in [(Path.home()/'Downloads','downloads'),(Path.home()/'OneDrive/Desktop','cloud-desktop'),(Path.home()/'OneDrive/Documents','cloud-docs'),(Path.home()/'Desktop','desktop'),(Path('D:/gpt'),'gpt'),(Path('D:/gpt/projects'),'projects'),(Path('D:/gpt/outputs'),'outputs'),(Path('D:/gpt/research'),'research-folder'),(Path('E:/CASM'),'upstream-copies')]:
  if parent.is_dir():
   for n in parent.iterdir():
    if (named(n.name) or n.name in targets) and not forbidden(n):roots.append((n,tag))
 for path,label in roots:walk(path,label)
 for j,p in enumerate(sorted(knownrepos,key=lambda p:(len(p.parts),str(p)))):
  git_scan(p,j);report()
 evidence=[dict(asset=mask(n),kind='image' if h in images else 'other',bytes=size,sha256=h,**{k:per[n][k] for k in ['disk_name','disk_size','archive_name','archive_size','git_name','git_size','exact']}) for n,(size,h) in targets.items()]
 with (H/'coverage.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,evidence[0]);w.writeheader();w.writerows(evidence)
 dump(H/'archives.json',archives);report();print('final',dict(c),err,len(events),flush=True)
if __name__=='__main__':
 done=set();start()