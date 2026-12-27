"""Metadata comparison only, never change locked labels."""
from pathlib import Path
import hashlib,json,sys,os,csv,collections,subprocess
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from preregister import B,read,sha
def version():
 spec=B/'latest.json'
 if not spec.exists():
  import urllib.request
  urllib.request.urlretrieve('https://zenodo.org/api/records/10895837',spec)
 d=json.loads(spec.read_bytes());assert str(d['id'])=='10895837'
 info={r['key']:r for r in d['files']};ld=json.loads((H/'avian-lock.json').read_bytes())
 assert info['annotated_recordings.zip']['checksum']==ld['files']['annotated_recordings.zip'][0]
 for n in ['acoustic_files.tsv','annotation_metadata.tsv','acoustic_annotations.tsv']:
  p=B/n
  if not p.exists():subprocess.run(['curl.exe' if os.name=='nt' else 'curl','-fLsS','--retry','2','--max-time','45','https://zenodo.org/records/10895837/files/'+n+'?download=1','-o',p],check=True)
  assert 'md5:'+hashlib.md5(p.read_bytes()).hexdigest()==info[n]['checksum']
  print(n,p.stat().st_size,p.open(encoding='utf-8-sig').readline().strip(),flush=True)
 return d,info
if __name__=='__main__':version()
