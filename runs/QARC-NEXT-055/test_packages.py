"""Run both distributions with their own included entry point in separate clean directories."""
from pathlib import Path
import sys,tempfile,hashlib,zipfile,subprocess
H=Path(__file__).resolve().parent
for line in (H/'checksums.txt').read_text().splitlines():
 h,n=line.split()
 with tempfile.TemporaryDirectory() as d:
  p=H/n;assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  print('archive',n,h,flush=True)
  with zipfile.ZipFile(p) as z:
   assert not z.testzip()
   for name in z.namelist():assert (Path(d)/name).resolve().is_relative_to(Path(d).resolve())
   z.extractall(d)
  subprocess.run([sys.executable,'-I','-B','-X','utf8','runs/QARC-NEXT-055/verify.py'],cwd=d,check=True)
print('PASS both archives',flush=True)
