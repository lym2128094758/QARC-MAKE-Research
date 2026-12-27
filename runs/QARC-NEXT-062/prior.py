from pathlib import Path
import tempfile,sys,os,subprocess,json,hashlib,zipfile,time
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-056-065'
assert __debug__
for n,name in [(42,'041/mini.py'),(55,'055/verify.py')]:
 h=A/'clean/runs'/('QARC-NEXT-%03d'%n);p=h/'core.zip'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==next(r.split()[0] for r in (h/'checksums.txt').read_text().splitlines() if r.endswith('core.zip'))
 with tempfile.TemporaryDirectory(dir=A) as tmp:
  with zipfile.ZipFile(p) as z:
   assert all((Path(tmp)/k).resolve().is_relative_to(Path(tmp).resolve()) for k in z.namelist())
   z.extractall(tmp)
  t=time.time()
  proc=subprocess.run([sys.executable,'-I','-B','-X','utf8','runs/QARC-NEXT-'+name],cwd=tmp,capture_output=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  print(n,proc.returncode,round(time.time()-t,2),proc.stdout.decode('utf8','replace')[-520:],proc.stderr.decode('utf8','replace')[-360:],flush=True);proc.check_returncode()
