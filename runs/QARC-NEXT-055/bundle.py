"""Run from the staging repository only. Package byte-accurate worktree files on a tracked allowlist."""
from pathlib import Path
import csv,gzip,hashlib,json,sys,subprocess,zipfile,shutil,re,io
H=Path(__file__).resolve().parent;R=H.parents[1];book='QARC-MAKE_科研过程与发现记录.md'
def run(n):return 'runs/QARC-NEXT-%03d/'%n
def git(*a):return subprocess.check_output(['git',*a],cwd=R).decode('utf8')
def digest(b):return hashlib.sha256(b).hexdigest()
def read(n):return (R/n).read_bytes()
def prep():
 global lock,files,tool,full,core
 lock={'runs/'+k for k in json.loads(read(run(54)+'lock.json'))['sha256']}
 paths=[run(n) for n in range(44,56)]
 files=set(git('ls-files','-z','--',*paths).split('\0'))-{''}
 files={n for n in files if not n.endswith(('.zip','/checksums.txt','/package-test.log'))}
 tool={run(33)+i for i in ['review.py','blind.py']}|{run(34)+'positions.jsonl.gz'}
 full=files|lock|tool|{book}
 core=lock|{book}|{n for n in files if n.startswith((run(46),run(55))) or n.startswith((run(53)+'audio/singapore',run(53)+'audio/casecheck')) or n.endswith(('/lock.json','/matrix.csv','/independent-plan.json','/engine.py','/evidence.svg','/evidence.png','/novelty-matrix.csv','/literature.csv','/complete.py','/pricing.py','/price_check.py','/pricing.gz','/external_check.py','-structure.csv','-structure.gz','-exceptions.json','-events.gz','-cells.csv','-bounds.csv','-transitions.csv','siglip-flow.gz','oidv2-flow.gz','versions-extra.csv','versions-extra.json'))}
 assert core<=full
 for n in full:
  assert Path(n).suffix.lower() not in ('.sqlite','.db','.exe','.pem','.key','.pt','.jpeg','.jpg','.wav','.tar')
  p=R/n;assert not p.is_symlink() and p.resolve().is_relative_to(R)
  data=read(n)
  if n.endswith('.gz'):data=gzip.decompress(data)
  if re.search(rb'(?i)(?:[cd]:[\\/]+users[\\/]+rog|wxid[_]|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_[a-z0-9_]{30,})',data.replace(b'\0',b'')):raise ValueError('private path/token '+n)
def pack(path,names,kind):
 names=sorted(names|{run(55)+'run.md',run(55)+'verify.py'})
 index=dict(kind=kind,files={n:digest(read(n)) for n in names})
 def add(z,n,b):
  p=zipfile.ZipInfo(n,(2026,1,1,0,0,0));p.compress_type=zipfile.ZIP_DEFLATED
  z.writestr(p,b)
 with zipfile.ZipFile(path,'w') as z:
  for n in names:add(z,n,read(n))
  add(z,'INDEX.json',json.dumps(index,indent=1,ensure_ascii=False).encode())
 with zipfile.ZipFile(path) as z:
  assert not z.testzip() and len(z.namelist())==len(names)+1
  for n,h in index['files'].items():assert digest(z.read(n))==h
 print(kind,len(names),path.stat().st_size,flush=True)
def build():
 for mode,names in [('full',full),('core',core)]:pack(H/(mode+'.zip'),names,mode)
 (H/'checksums.txt').write_bytes(''.join(digest((H/n).read_bytes())+'  '+n+'\n' for n in ['full.zip','core.zip']).encode())
def deliver(d):
 d.mkdir(parents=True,exist_ok=True)
 ref=git('rev-parse','HEAD').strip()
 assert ref==git('rev-parse','FETCH_HEAD').strip()
 def pick(*nums):return {n for n in full if any(n.startswith(run(i)) for i in nums)}
 def put(name,n):shutil.copyfile(R/n,d/name)
 text=read(book).decode('utf-8-sig')
 text=re.sub(r'\]\((?:\./)?(?=(?:runs|paper|reviews|tasks)/)','](https://github.com/lym2128094758/QARC-MAKE-Research/blob/'+ref+'/',text)
 (d/'01_科研过程与发现记录.md').write_text(text,encoding='utf8')
 for name,n in [('02_原始主线验收矩阵.csv',run(53)+'matrix.csv'),('15_研究方向决策矩阵.csv',run(55)+'decision.csv')]:
  (d/name).write_text(read(n).decode('utf-8-sig'),encoding='utf-8-sig',newline='')
 with (d/'03_文献调研与创新性矩阵.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  groups=[list(csv.DictReader(io.StringIO(read(run(44)+s).decode('utf-8-sig')))) for s in ['novelty-matrix.csv','literature.csv']]
  cols=list(dict.fromkeys(k for g in groups for row in g for k in row))
  w.writerow(['记录类型']+cols)
  for label,group in zip(['命题对照','来源核验'],groups):
   for row in group:w.writerow([label]+[row.get(k,'') for k in cols])
 with (d/'04_多最优解统计结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  for i in [45,50]:
   rows=csv.reader(io.StringIO(read(run(i)+'statistics.csv').decode('utf-8-sig')));head=next(rows)
   if i==45:header=head;w.writerow(['stage']+head)
   assert header==head
   for r in rows:w.writerow([i]+r)
 for name,names in [
  ('05_数学理论与独立验证',pick(44,45,46,54)|core),
  ('06_语义风险与新算法实验',pick(45,46,47,48,51)|{n for n in lock if n.startswith(run(50))}),
  ('07_真实反例与失败案例',pick(45,48)|{n for n in full if any(v in n for v in ['case','exception','failure','reversal','first','-class.','.err','structure','-overlap.','-bounds.','-events.'])}),
  ('08_独立数据集实验结果',pick(45,50,51,53)|lock),
  ('09_人工盲标与主动标注工具',pick(49)|tool|{run(45)+'graphs.json',run(50)+'acquisition.csv',run(52)+'new-labels.csv',run(52)+'label-need.json'}),
  ('10_统计分析与可视化',pick(52)|{n for n in files if n.endswith(('.csv','.svg','.png'))})]:pack(d/(name+'.zip'),names,name)
 for name,n in [('11_完整科研审查包.zip','full.zip'),('12_核心精简审查包.zip','core.zip'),('13_剩余研究问题.md','remaining.md'),('14_一键复现与继续运行说明.md','run.md')]:put(name,run(55)+n)
 for i,n in [(11,'full.zip'),(12,'core.zip')]:
  assert digest(next(d.glob(str(i)+'_*')).read_bytes())==digest((H/n).read_bytes())
 assert len(list(d.glob('[0-9][0-9]_*')))==15
 print(ref,'PASS 15')
if __name__=='__main__':
 prep()
 if sys.argv[1]=='build':build()
 elif sys.argv[1]=='deliver':deliver(Path(sys.argv[2]))
 elif sys.argv[1]=='scan':print(len(full),len(core))
 else:raise ValueError(sys.argv[1])
