"""Resolve split ZIP, read-only partial-repository LFS fallback, metadata-led historical lookup."""
from pathlib import Path
import sys,struct,bisect,zlib,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scan import *
def git(repo,*a,check=True):
 return subprocess.run(['git','--no-optional-locks','-C',str(repo),*a],env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0',GIT_TERMINAL_PROMPT='0'),check=check,capture_output=True,timeout=65)
def git_more():
 report=[]
 for p in [Path('E:/CASM'),R,Path('D:/gpt/projects/QARC-MAKE-Research'),Path('E:/QCRA/.qarc_remote_review'),A/'QARC-044-055/upstream']:
  if not p.is_dir():continue
  base=Path(git(p,'rev-parse','--path-format=absolute','--git-common-dir').stdout.decode().strip())
  partial=git(p,'config','--get','remote.origin.promisor',check=False).stdout.strip()==b'true'
  refs=git(p,'for-each-ref','--format=%(objectname)').stdout.decode().splitlines()
  lfs=base/'lfs/objects';fs=list(lfs.glob('*/*/*')) if lfs.is_dir() else []
  for f in fs:
   if f.name in digest:check('lfs',digest[f.name],f.stat().st_size,f.name,f.read_bytes)
  row=dict(head=git(p,'rev-parse','HEAD').stdout.decode().strip(),refs=len(set(refs)),promisor=partial,lfs_local_files=len(fs))
  if not partial:
   raw=git(p,'cat-file','--batch-all-objects','--batch-check=%(objectname) %(objecttype) %(objectsize)').stdout.splitlines()
   matches={x.split()[0].decode() for x in raw if x.split()[1]==b'blob' and int(x.split()[2]) in sizes}
   reachable={x.split(b' ')[0].decode() for x in git(p,'rev-list','--all','--reflog','--objects').stdout.splitlines()}
   row.update(db_headers=len(raw),db_same_size=len(matches),unmapped_same_size=len(matches-reachable))
   if p==Path('E:/CASM'):
    remote=git(p,'ls-remote','--heads','--tags','origin').stdout.decode().splitlines()
    row['public_ref_match']=[dict(ref=r.split()[1],oid=r.split()[0],available=r.split()[0] in refs) for r in remote]
    row['upstream_source_count']=len(git(p,'log','--all','--format=%H','--','paper-MAKE-E-L0').stdout.splitlines())
    row['known_external_mirror_links']=len(git(p,'grep','-IilE',r'https?://[^ ]*(zenodo|osf\.io|figshare|huggingface|drive\.google|pan\.baidu|gitee|github.com/releases)','origin/main','--','paper-MAKE-E-L0/*.md',check=False).stdout.splitlines())
  else:
   row['covered_by_full_repo']=row['head'] in report[0]['refs_in_full']
  if p==Path('E:/CASM'):row['refs_in_full']=sorted(set(refs))
  report.append(row);print('repo',len(report),row,flush=True)
 return report
def split():
 root=A/'QARC-044-055/audio'
 names=[root/('labelled.z0'+str(i)) for i in range(1,5)]+[root/'labelled.zip']
 offsets=[0]
 for p in names:offsets.append(offsets[-1]+p.stat().st_size)
 files=[p.open('rb') for p in names]
 def readat(pos,n):
  acc=b''
  while len(acc)<n:
   i=bisect.bisect_right(offsets,pos)-1
   f=files[i];f.seek(pos-offsets[i]);b=f.read(n-len(acc));assert b
   acc+=b;pos+=len(b)
  return acc
 pos=4;types=Counter()
 assert readat(0,4)==b'PK\x07\x08'
 while True:
  h=readat(pos,30)
  if h[:4]==b'PK\x01\x02':break
  assert h[:4]==b'PK\x03\x04'
  ver,flags,method,t,d,crc,size,plain,n,x=struct.unpack('<5H3I2H',h[4:])
  assert method in (0,8) and not flags&9
  name=readat(pos+30,n).decode(errors='replace');pos+=30+n+x
  def blob():
   b=readat(pos,size)
   if method==8:b=zlib.decompress(b,-15)
   assert zlib.crc32(b)==crc;return b
  if not forbidden(name) and not name.endswith('/'):
   check('split',name,plain,'SINGA-split',blob);types[Path(name).suffix]+=1
  pos+=size
 for f in files:f.close()
 return types
def run():
 other={}
 if len(sys.argv)>1:
  p=Path(sys.argv[1]);assert p.name=='QARC_首轮验证与实验路线.zip'
  other['first_attachment_sha256']=sha(p.read_bytes());inspect_archive(p,p,'original-attachment')
  other['first_attachment_members']=archives[-1]['members']
 other['split_types']=split()
 for n in Path(tempfile.gettempdir()).iterdir():
  if n.name.lower().startswith(('qarc','qcra','make-e-l0','casm')) and not forbidden(n) and not skip(n):
   if n.is_file():disk(n,'temp')
   elif n.is_dir():
    for pt,dirs,fs in os.walk(n):
     dirs[:]=[dn for dn in dirs if not forbidden(Path(pt)/dn) and not skip(Path(pt)/dn) and dn!='.git']
     for name in fs:disk(Path(pt)/name,'temp')
 other['git']=git_more()
 other.update(extras=c,errors=err,events=events,seconds=round(time.monotonic()-tic,3))
 dump(H/'supplement.json',other);print('extras',c,err,len(events))
if __name__=='__main__':run()