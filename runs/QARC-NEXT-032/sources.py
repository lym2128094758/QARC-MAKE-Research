import subprocess,sys,hashlib,json,re,csv
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1];up='dfa52ae267cc1b1599f05e4836398f72c62e552c'
p='paper-MAKE-E-L0/';source=[]
def add(name,s,repo):
 text=s.decode('utf-8-sig')
 source.append([repo,name,len(s),hashlib.sha256(s).hexdigest(),len(text.splitlines()),' / '.join(x for x in text.splitlines() if x.startswith('## '))[:1200]])
for path in ['AGENTS.md','START_HERE.md']+[p+x for x in ['NEXT_AUTHOR_HANDOFF_20261223.md','Revision-Risk-Audit-zh.md','Paper-Scope.md','working-v2/Experiment-Plan-v2.md','working-v2/Formula-Audit-zh.md','audit/round2/Audit-Baseline-SHA256.csv']]:
 add(path,subprocess.check_output(['git','-C',sys.argv[1],'show',up+':'+path]),'CASM@'+up)
for name in ['AGENTS.md','README.md','tasks/NEXT_TASK.md','QARC-MAKE_科研过程与发现记录.md']+[f'runs/QARC-NEXT-{j:03}' for j in [1,2,7,8,10,11,13,14,15,16,18,30,31]]+['runs/QARC-LONG-001','runs/QARC-LONG-002']:
 tree=subprocess.check_output(['git','ls-tree','-r','--name-only','-z','2357fc7','--',name],cwd=R).decode().strip('\0').split('\0')
 for q in tree:
  f=R/q
  if name.endswith('007') and f.name not in ('README.md','RUN.md','approved.json','prevalence.json'):continue
  if f.suffix=='.md' or f.name in ('check.py','results.json','PLAN.json','protocol.json') and f.stat().st_size<300000:
   add(q,subprocess.check_output(['git','show','2357fc7:'+q],cwd=R) if q.startswith('QARC-MAKE_') else f.read_bytes(),'QARC@2357fc7')
with (H/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['source','path','bytes','sha256','lines','headings']);w.writerows(source)
print('documents',len(source),'lines',sum(x[4] for x in source))
