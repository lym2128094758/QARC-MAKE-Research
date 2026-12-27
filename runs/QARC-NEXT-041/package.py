"""Create review archives from tracked files, excluding all media, private work areas, signing data and test queues."""
import csv,hashlib,json,zipfile,subprocess,sys,os,io
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1];T=H.parent/'QARC-NEXT-042'
def tracked():
 return subprocess.check_output(['git','ls-files','-z','--','runs/QARC-NEXT-03[2-9]/*','runs/QARC-NEXT-04[0-3]/*','QARC-MAKE_科研过程与发现记录.md'],cwd=R).decode().strip('\0').split('\0')
def sha(x):return hashlib.sha256(x).hexdigest()
def pinned(files):
 return {k:sha((R/k).read_bytes()) for k in sorted(files)}
def main():
 full=json.loads((H/'full-sha.json').read_bytes())
 mini={k for k in full if any('NEXT-'+t+'/' in k for t in ['036','037','040'])}
 mini.update(['runs/QARC-NEXT-034/positions.jsonl.gz','runs/QARC-NEXT-038/paired.csv.gz'])
 mini.update('runs/QARC-NEXT-043/'+x for x in ['verify.py','results.csv','positions.jsonl.gz'])
 (H/'mini-sha.json').write_bytes((json.dumps(pinned(mini),indent=1)+'\n').encode())
 use={k for k in tracked() if not k.endswith(('.zip','checksums.txt','.pyc')) and '/__pycache__/' not in k}
 mini.update(k for k in use if k.startswith('QARC-MAKE_') or k.startswith('runs/QARC-NEXT-042/') or k.endswith(('mainline-acceptance.csv','mini.py','mini-sha.json','signoff.csv','requirements.txt','receipt.json','counterexample.json','second.json','prefix.json','updates.json','contrast.json','strategies.csv','039/summary.csv','034/actions.csv','034/paired.csv','035/semantic.csv','033/coverage.json','033/extension.json','038/scan.json','038/effect.json')))
 package=[]
 for name,paths in [('core',mini),('full',set(full)|use)]:
  out=T/(name+'.zip')
  sums={}
  with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
   for k in sorted(paths):
    assert not any(w in k.lower() for w in ('/qarc-next-007/','private/','/paper/','.sqlite','crosswalk','reviewed.csv','/baseline.csv','/history/'))
    assert not k.endswith(('.pt','.safetensors','.wav','.mp3','.jpg','.jpeg','.pth','.pkl','.zip'))
    data=(R/k).read_bytes()
    if k in full and sha(data)!=full[k]:
     lf=data.replace(b'\r\n',b'\n')
     data=next(v for v in [lf,lf.replace(b'\n',b'\r\n')] if sha(v)==full[k])
    if k.endswith(('.py','.md','.csv','.json','.log','.txt','.ps1')):
     assert not any(x in data.lower() for x in [b'wx'+b'id_',b'gh'+b'p_',b'github'+b'_pat_',b':\\'+b'users\\',b':/'+b'users/']),k
    sums[k]=sha(data)
    def put(path,content):
     info=zipfile.ZipInfo(path,(2026,12,27,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,content)
    put(k,data)
   put('SHA256.json',json.dumps(sums,ensure_ascii=False,indent=1).encode())
  with zipfile.ZipFile(out) as f:
   assert f.testzip() is None and all(sha(f.read(k))==v for k,v in sums.items())
  print(out.name,len(sums),out.stat().st_size)
  package.append(sha(out.read_bytes())+'  '+out.name)
 (T/'checksums.txt').write_bytes(('\n'.join(package)+'\n').encode())
if __name__=='__main__':main()
