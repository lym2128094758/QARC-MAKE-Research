"""Replay the original scripts at the approved validation IDs. All raw files stay in a new scratch folder."""
from pathlib import Path
import os,sys,subprocess,hashlib,json,time,concurrent.futures
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065';W=B/'same-id';S=B/'scripts'
U=Path(os.getenv('QARC_UPSTREAM','E:/QCRA/.qarc_sync'));H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
 os.environ.update(QARC_WORK=str(B),QARC_VAL_DIR=str(W),QARC_PAPERS_DIR=str(A/'QARC-032-042/A0/papers'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 sys.path.insert(0,str(S))
def execjob(job):
 name,arg=job
 prepare()
 if name=='l1':
  import m4_l1_cert as mod
  results=mod.worker(arg)
  return results
 import step0_l0_split as split
 return split.worker((arg,3000+arg[0]))
def main():
 prepare()
 for name in ['step0_confirm','step0_l0_split','m4_m5_l0','m5_eval','m4_l1_cert','m6_extended','verify_l1_cert','verify_l0','export_calibration_metadata']:
  (S/(name+'.py')).write_bytes(subprocess.check_output(['git','-C',U,'show','dfa52ae:paper-MAKE-E-L0/repro/scripts/'+name+'.py']))
 print('scripts',[(p.name,sha(p)) for p in sorted(S.glob('*.py'))],flush=True)
 t=time.time()
 for name,out in [('step0_l0_split','l0_hidden_split'),('m4_m5_l0','m4_m5_l0_results'),('m5_eval','m5_eval_results'),('m4_l1_cert','m4_l1_certificates')]:
  target=W/(out+'.json');cp=B/(out+'.ok')
  if cp.exists() and target.exists() and cp.read_text()==sha(target):print('cached',name);continue
  if (B/'STOP').exists():break
  print('start',name,flush=True)
  proc=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(S/(name+'.py'))],cwd=S)
  if proc.returncode:print('failed',name);continue
  cp.write_text(sha(target));print('completed',name,sha(target),time.time()-t,flush=True)
if __name__=='__main__':main()
