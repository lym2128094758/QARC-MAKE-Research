"""Offline publication allowlist. Only the independent research tree and necessary historical inputs."""
from pathlib import Path
import sys,tempfile,subprocess as sp,hashlib,zipfile,json,shutil,os,csv
import runpy
inputs=runpy.run_path(str(Path(__file__).with_name("queue.py")))["inputs"]
H=Path(__file__).resolve().parent;R=H.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def task(i):return f'runs/QARC-NEXT-{i:03d}'
def main():
 out=Path(sys.argv[1]).resolve();out.mkdir(exist_ok=True,parents=True)
 def git(*a):return sp.check_output(['git','-C',str(R),*a])
 commit=git('rev-parse','HEAD').decode().strip()
 if git('branch','--show-current').strip()!=b'research/qarc-067-080':raise ValueError('wrong branch')
 files=['runs/'+s for s in inputs()]+['QARC-MAKE_科研过程与发现记录.md']
 tracked=git('ls-tree','-r','--name-only','-z',commit,*map(task,range(67,81))).decode().split('\0')
 files=sorted(set(files+list(filter(None,tracked))))
 if any('QARC-NEXT-007/' in s or s.endswith(('.pt','.npz','.jpg','.sqlite','.db','.safetensors','.env')) for s in files):raise ValueError('scope')
 with tempfile.TemporaryDirectory() as td:
  path=Path(td)/'raw.zip'
  git('-c','core.autocrlf=false','archive','-o',str(path),commit,'--',*files)
  with zipfile.ZipFile(path) as z:data={s:z.read(s) for s in files}
  for i,s in {1:'QARC-MAKE_科研过程与发现记录.md',2:task(67)+'/literature.csv',3:task(67)+'/matrix.csv',10:task(76)+'/README.md',12:task(80)+'/decision.csv',13:task(80)+'/README.md',16:task(80)+'/run.md'}.items():
   stem={1:'科研过程与发现记录',2:'数学理论文献数据库',3:'创新性与已有理论对照矩阵',10:'独立真实实验基准说明',12:'研究方向决策矩阵',13:'剩余问题及下一阶段研究建议',16:'一键复现与继续运行说明'}[i]
   b=data[s]
   if s.endswith('.md'):
    import re,posixpath
    def link(m):
     p=posixpath.normpath(posixpath.join(posixpath.dirname(s),m[1].replace(chr(92),'/')))
     return '](https://github.com/lym2128094758/QARC-MAKE-Research/blob/'+commit+'/'+p+')'
    b=re.sub(r'\]\((?!https?://|#|file:)([^)\n]+)\)',link,b.decode('utf8')).encode('utf8')
   (out/(f'{i:02}_'+stem+Path(s).suffix)).write_bytes(b)
  specs={4:('五位置判据证明与验证',[66,68,69,70,73]),5:('六位置及更大规模分类',[70,73,79]),6:('一般图与超图理论研究',[68,70,71,72,73,79]),7:('新算法与独立验证程序',list(range(67,81))),8:('数学反例及真实反例库',[66,69,74,75,76,77]),9:('非同质代价与部分真值研究',[74,77,75]),11:('算法效率与性能对照',[68,70,71,72,73,78]),14:('完整科研审查包',list(range(67,81))),15:('核心精简科研审查包',[67,69,72,74,75,76,77,80])}
  report={}
  for i,(name,ns) in specs.items():
   dest=out/f'{i:02}_{name}.zip'
   group={s:b for s,b in data.items() if any(s.startswith(task(n)+'/') for n in ns) or s.startswith('runs/QARC-NEXT-0') and int(s.split('/')[1].split('-')[-1].rstrip('B'))<67 or i==14}
   if i==4:group={s:b for s,b in group.items() if not s.startswith(task(70)+'/n') and not s.endswith('rejected-n6r2.txt')}
   if i==15:
    group={s:b for s,b in group.items() if s.endswith(('.md','.py','games.json','summary.csv','decision.csv','result.json','query.csv','literature.csv','matrix.csv','manifest.json','check.json','onebit.csv','rows.csv','vectors.csv','trees.json','inverse.json','.gz','marginal.csv','graphs.json','onebit.json'))}
   if i==7:group={s:b for s,b in group.items() if not s.endswith('rejected-n6r2.txt')}
   info=f'Source {commit}\nPython 3.14.5. Complete workflow in archive 14. Subsets require dependencies in the source repository. All data are exploratory.\n'
   group['SOURCE.txt']=info.encode()
   manifest=''.join(sha(b)+'  '+s+'\n' for s,b in sorted(group.items()))
   with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for s,b in group.items():z.writestr(s,b)
    z.writestr('SHA256SUMS.txt',manifest)
   with zipfile.ZipFile(dest) as z,tempfile.TemporaryDirectory(dir=td) as tmp:
    assert z.testzip() is None
    z.extractall(tmp)
    for line in (Path(tmp)/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
     h,s=line.split('  ',1);assert sha((Path(tmp)/s).read_bytes())==h
    cmds={4:[[73,'audit.py','../QARC-NEXT-068/small.jsonl']],5:[[79,'burnside.py']],6:[[73,'cutcheck.py'],[73,'sparsecheck.py']],7:[[79,'reviewer.py']],8:[[75,'verify.py']],9:[[74,'verify.py'],[77,'value.py','--check']],11:[[78,'summarize.py']],14:[[80,'queue.py','--fresh']],15:[[75,'verify.py'],[77,'value.py','--check'],[67,'check.py']]}
    for n,*args in cmds[i]:
     p=sp.run([sys.executable,'-B',*args],cwd=Path(tmp)/task(n),stdout=sp.PIPE,stderr=sp.STDOUT)
     print(i,n,p.returncode,p.stdout.decode('utf8',errors='replace')[-350:],flush=True)
     if p.returncode:raise RuntimeError((i,args))
   report[dest.name]=[sha(dest.read_bytes()),len(group),dest.stat().st_size]
  (out/'SHA256SUMS.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.glob('[0-9][0-9]_*'))),encoding='utf8')
  print(json.dumps(report,ensure_ascii=False,indent=1));print('PASS',len(report),commit)
if __name__=='__main__':main()

