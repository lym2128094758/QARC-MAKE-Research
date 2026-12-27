"""Check with a second interpreter from a fresh directory, using only the listed open inputs."""
from pathlib import Path
import subprocess,sys,shutil,json,tempfile,os,time,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1];A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))
def main():
 t=time.perf_counter();inputs=[];expected=[]
 for script in ['audit.py','compare.py','challenge.py']:inputs.append(H/script)
 for tag in ('045','050'):
  p=R/('QARC-NEXT-'+tag)
  inputs += [p/x for x in ('contracts.gz','decisions.gz','graphs.json','membership.csv','statistics.csv')]
  inputs += [R/'QARC-NEXT-047'/(tag+'-risk.gz'),R/'QARC-NEXT-052'/(tag+'-estimates.csv')]
  expected += [H/(tag+suffix) for suffix in ['-bounds.csv','-challenge.json']]
 inputs += [R/'QARC-NEXT-049'/x for x in ('verify49.py','problem.json','minimum.csv','sign.csv','simulation.jsonl.gz')]
 scratch=A/'QARC-044-055/active';scratch.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=scratch) as d:
  root=Path(d)
  for src in inputs:
   dst=root/src.relative_to(R)
   dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
  def invoke(*cmd):
   return subprocess.check_output([sys.executable,'-I','-B',*cmd],cwd=root,text=True).strip()
  print(invoke('-c','import sys,numpy,scipy;print(sys.version, numpy.__version__, scipy.__version__)'),flush=True)
  home=H.relative_to(R)
  for n in ('045','050'):
   for script in ('audit.py','compare.py','challenge.py'):
    result=invoke(str(home/script),n)
    if script!='challenge.py':print(script,n,json.loads(result).get('status',json.loads(result).get('receipt')),flush=True)
    else:print(script,result,flush=True)
  print(invoke('QARC-NEXT-049/verify49.py'),flush=True)
  for p in expected:
   before=p.read_bytes().replace(b'\r\n',b'\n');after=(root/p.relative_to(R)).read_bytes().replace(b'\r\n',b'\n')
   assert before==after,p.name
   print('LF SHA256',p.name,hashlib.sha256(after).hexdigest())
  print('PASS',len(inputs),'isolated input files, elapsed',round(time.perf_counter()-t,3))
if __name__=='__main__':main()
