from pathlib import Path
import json,subprocess,sys,hashlib,csv,time,platform
H=Path(__file__).resolve().parent
import tempfile; tmp=tempfile.TemporaryDirectory(); out=Path(tmp.name)/'replay.log'
cmds=[([sys.executable,'-I','-B',str(H.parent/'QARC-NEXT-061/portable.py')],'SINGA_PORTABLE'),([sys.executable,'-I','-B',str(H.parent/'QARC-NEXT-061/avian_audit.py'),'--check'],'AVIAN_AUDIT')]
rows=[]
with out.open('w',encoding='utf8') as f:
 for c,n in cmds:
  t=time.time();p=subprocess.run(c,cwd=H,stdout=f,stderr=subprocess.STDOUT,text=True)
  rows.append({'name':n,'returncode':p.returncode,'seconds':round(time.time()-t,3)})
print(json.dumps({'python':platform.python_version(),'rows':rows},indent=2))
assert out.read_text(encoding='utf8')==(H/'replay.log').read_text(encoding='utf8')
assert all(x['returncode']==0 for x in rows)


