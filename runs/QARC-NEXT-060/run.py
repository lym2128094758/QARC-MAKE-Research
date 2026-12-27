"""Read-only regression, complete trace-to-table run or minimal standard library audit."""
import sys,subprocess,os,time,platform
from pathlib import Path
H=Path(__file__).resolve().parent
for name in (['verify'] if '--minimal' in sys.argv else ['actions','metrics','conditional','draw','survival','audio','consistency','verify']):
 print('check',name,flush=True)
 subprocess.run([sys.executable,'-I','-B','-X','utf8',H/(name+'.py'),'--check'],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'))
print('PASS',platform.python_version(),platform.machine())
