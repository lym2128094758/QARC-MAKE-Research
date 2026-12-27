"""Run the bundled checks without network or private metadata."""
import sys,subprocess,hashlib,json,os
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1]
if not __debug__:raise RuntimeError('assertions required')
for name,sha in json.loads((H/'mini-sha.json').read_bytes()).items():
 p=R/name
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError(name)
for n in ['036','037','040','043']:
 subprocess.run([sys.executable,'-I','-B',R/f'runs/QARC-NEXT-{n}/verify.py'],check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
print('PASS receipt checks, graph witnesses, held-out M5 and feature-level replay. No media training or original-source access.')
