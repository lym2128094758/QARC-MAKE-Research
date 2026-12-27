"""Read upstream Git objects without checking out or writing upstream files."""
from pathlib import Path
import sys,subprocess,hashlib,time,json,platform
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]; A=Path(sys.argv[1]);A.mkdir(exist_ok=True,parents=True)
base=A/'baseline.csv'; rev='dfa52ae267cc1b1599f05e4836398f72c62e552c'
if not base.exists():base.write_bytes(subprocess.check_output(['git','-C',sys.argv[2],'show',rev+':paper-MAKE-E-L0/audit/round2/Audit-Baseline-SHA256.csv']))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base)=='69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38'
(A/'private').mkdir(exist_ok=True)
log={'python':platform.python_version(),'numpy':np.__version__,'sha':sha(base),'upstream':rev,'crlf':base.read_bytes().count(b'\r\n')}
for name,script,params in [('F.log','LONG-002/F/verify.py',[]),('private/blind.csv','NEXT-031/check.py',[base,'--blind']),('replay.json','NEXT-031/check.py',[base])]:
 t=time.perf_counter()
 data=subprocess.check_output([sys.executable,'-I',H.parent/('QARC-'+script),*params],cwd=R)
 (A/name).write_bytes(data)
 log[name]=[round(time.perf_counter()-t,4),sha(A/name),len(data.splitlines())]
def flat(obj,k=''):
 if isinstance(obj,dict):return {p:v for a,b in obj.items() for p,v in flat(b,k+'/'+a).items()}
 if isinstance(obj,list):return {p:v for i,b in enumerate(obj) for p,v in flat(b,k+'/'+str(i)).items()}
 return {k:obj}
a=H.parent/'QARC-NEXT-031/results.json'
b=A/'replay.json'
x,y=[flat(json.loads(i.read_bytes())) for i in [a,b]]
assert x.keys()==y.keys()
diff={k:[v,y[k]] for k,v in x.items() if v!=y[k]}
assert all(isinstance(v,float) and abs(v-w)<1e-12 for v,w in diff.values()),diff
log.update(fields=len(x),exact_fields=len(x)-len(diff),differences=diff,byte_equal=sha(a)==sha(b),normalized_equal=a.read_bytes().replace(b'\r\n',b'\n')==b.read_bytes().replace(b'\r\n',b'\n'),F=(A/'F.log').read_text())
(A/'replay-check.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
print(str(log)[:1000])
