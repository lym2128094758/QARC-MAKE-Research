"""Offline acceptance. Run from any directory with Python, NumPy and SciPy."""
import subprocess,sys,time,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]
cases=['081/drift','085/check','088/verify','089/family','090/limit','091/check','093/evaluate','093/check93','093/exact93','093/bounds','095/verify','096/cases']
failed=[]
for case in cases:
    script=root/('runs/QARC-NEXT-'+case+'.py')
    start=time.monotonic()
    cmd=[sys.executable,'-B',str(script)]
    if case.startswith(('090','093','096')):cmd.append('--check')
    rc=subprocess.run(cmd,cwd=root,env=dict(os.environ,PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')).returncode
    print(case,rc,round(time.monotonic()-start,3),'s',flush=True)
    if rc:failed.append(case)
if failed:raise SystemExit('FAILED '+str(failed))
import csv
with (root/'runs/QARC-NEXT-092/conditions.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
bad=[r for r in rows if abs(float(r['random_hidden'])-float(r['deprecated_reduction']))>1e-8]
print('historical full dimension differences',len(bad))
assert len(rows)==7536 and len(bad)==80
print('PASS offline',len(cases))
