from pathlib import Path
import json,hashlib,zipfile,tempfile,subprocess,sys,os,shutil
H=Path(__file__).resolve().parent;R=H.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,files,kind):
 info=dict(kind=kind,files={k:sha(b) for k,b in sorted(files.items())})
 with zipfile.ZipFile(p,'w') as z:
  for k,b in sorted({**files,'INDEX.json':json.dumps(info,indent=1,ensure_ascii=False).encode()}.items()):
   a=zipfile.ZipInfo(k,(2026,1,1,0,0,0));a.compress_type=zipfile.ZIP_DEFLATED
   z.writestr(a,b)
 with zipfile.ZipFile(p) as z:
  assert not z.testzip() and len(z.namelist())==len(files)+1
  for k,h in info['files'].items():assert sha(z.read(k))==h
 print(kind,len(files),p.stat().st_size,sha(p.read_bytes()),flush=True)
def build():
 names={8:'evidence/m6-table.csv',10:'evidence/visual-cells.csv evidence/l1-cells.csv evidence/anti4-summary.json',30:'02_论文主张与证据矩阵.csv',34:'actions.csv',39:'summary.csv',53:'sequential.csv audio/singapore.json.gz',56:'acceptance-baseline.csv',58:'verify.py tables.py historical.json m5_eval_results.json m6_extended_results.json step0_confirm_results.json rn50_eval_results.json pairs.csv rates.csv flags.npz conditions.csv clean.npz m4.json.gz l1.json.gz control.json.gz labels.gz',59:'evidence.csv',60:'verify.py masks.csv action.csv quality.csv paired.csv audio-masks.csv trace.jsonl.gz',61:'README.md portable.py sensors.csv times.csv concentration.json avian_audit.py avian-admission.json avian-lock.json avian-scores.gz avian-sites.csv avian-summary.json',62:'flow.py replay.py network.json requirements.txt signoff.csv',64:'check.py audit.json'}
 files={}
 for n,ns in names.items():
  for key in ns.split():
   p=R/'runs'/('QARC-NEXT-%03d'%n)/key;files[p.relative_to(R).as_posix()]=p.read_bytes()
 for a,b in [('README.md','readme.md'),('run.ps1','run.ps1'),('run.sh','run.sh')]:files[a]=(H/b).read_bytes().replace(b'\r\n',b'\n')
 write(H/'reproduction.zip',files,'reproduction')
def test():
 B=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-056-065'
 with tempfile.TemporaryDirectory(dir=B/'clean') as tmp:
  p=Path(tmp)
  with zipfile.ZipFile(H/'reproduction.zip') as z:z.extractall(p)
  cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(p/'run.ps1'),'Verify',sys.executable] if os.name=='nt' else [sys.executable,'-I','-B',p/'runs/QARC-NEXT-062/replay.py','Verify']
  proc=subprocess.run(cmd,cwd=p)
  doc=json.loads((p/'receipts/last.json').read_bytes())
  out=H/'recheck';out.mkdir(exist_ok=True)
  for f in (p/'receipts').rglob('*.log'):shutil.copyfile(f,out/f.name)
  (out/'receipt.json').write_text(json.dumps(doc,indent=1));proc.check_returncode()
  assert doc['state']=='PASS'
  f=p/'runs/QARC-NEXT-058/rates.csv';f.write_bytes(f.read_bytes()+b' ')
  result=subprocess.run([sys.executable,'-I','-B',p/'runs/QARC-NEXT-062/replay.py'],cwd=p,capture_output=True)
  assert result.returncode!=0 and b'rates.csv' in result.stderr
  print('PASS rejected changed evidence')
if __name__=='__main__':build();test()
