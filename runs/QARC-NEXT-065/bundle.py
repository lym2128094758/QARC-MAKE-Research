from pathlib import Path
import sys,subprocess,zipfile,json,hashlib,shutil,re
H=Path(__file__).resolve().parent;R=H.parents[1]
def stage(n):return H.parent/('QARC-NEXT-%03d'%n)
sys.path.insert(0,str(stage(62)))
from package import write,sha
book=R/'QARC-MAKE_科研过程与发现记录.md'
packs=[stage(62)/'reproduction.zip',H/'full.zip',H/'core.zip']
def key(p):return p.relative_to(R).as_posix()
def build():
 with zipfile.ZipFile(packs[0]) as z:small={k:z.read(k) for k in z.namelist() if k!='INDEX.json'}
 big=small.copy()
 files=subprocess.check_output(['git','ls-files','-z','--',*[key(stage(n)) for n in range(56,66)]],cwd=R).decode().split('\0')
 for k in filter(None,files):
  p=R/k
  if p in packs or p==H/'checksums.txt':continue
  data=p.read_bytes()
  if k in big:assert big[k]==data,k
  big[k]=data
  if p.parent==H or p.name in ['findings.md','inventory.csv','dependencies.csv','minimum.md','byte-sensitivity.csv','priority-glossary.csv','survival.log','installer.json'] or p.suffix=='.svg' or '/tool/' in k:small[k]=data
 big[book.name]=book.read_bytes()
 assert len(big)>200 and key(H/'final.csv') in small
 write(packs[1],big,'full');write(packs[2],small,'core')
 (H/'checksums.txt').write_text(''.join(sha(p.read_bytes())+'  '+key(p)+'\n' for p in packs),encoding='utf8')
def desktop(dst):
 dst.mkdir(exist_ok=True)
 commit=subprocess.check_output(['git','rev-parse','FETCH_HEAD'],cwd=R).decode().strip()
 assert commit==subprocess.check_output(['git','rev-parse','HEAD'],cwd=R).decode().strip()
 root='https://github.com/lym2128094758/QARC-MAKE-Research/blob/'+commit+'/'
 sources=[H/'final.csv',book,H/'settlement.md',stage(57)/'inventory.csv',stage(63)/'minimum.md',stage(59)/'evidence.csv',stage(59)/'tool',stage(60)/'findings.md',stage(61)/'findings.md',*packs,H/'human.md',H/'run.md']
 names='原始主线最终验收矩阵.csv 科研过程与发现记录.md 八项遗留问题解决情况.md 历史资产恢复清单.csv 仍需刘祥提供的最小文件清单.md 真实标注恢复结果.csv 剩余人工盲标工具 M5原评价与替代方案对照.md 跨领域验证与限制.md 独立复现一键运行包.zip 完整科研审查包.zip 核心精简审查包.zip 仍需人工介入的问题.md 实验复现与继续运行说明.md'.split()
 for i,(p,n) in enumerate(zip(sources,names,strict=True),1):
  q=dst/('%02d_'%i+n)
  if p.is_dir():shutil.copytree(p,q,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'));continue
  if p.suffix=='.md':
   s=p.read_text(encoding='utf-8-sig')
   if i==8:s+='\n\n'+(stage(58)/'findings.md').read_text(encoding='utf8')
   if i==14:s+='\n\n## 远端核对\n\n[固定提交]('+root.replace('/blob/','/commit/').rstrip('/')+')\n\n~~~text\n'+(H/'checksums.txt').read_text()+'~~~\n'
   q.write_text(re.sub(r'\]\((?:\./)?(?=(?:runs|paper|reviews|tasks)/)',']('+root,s),encoding='utf8')
  else:
   shutil.copyfile(p,q);assert sha(q.read_bytes())==sha(p.read_bytes())
   if p in packs:
    h=sha(q.read_bytes());assert h in (H/'checksums.txt').read_text()
    assert h==sha(subprocess.check_output(['git','show',commit+':'+key(p)],cwd=R))
    with zipfile.ZipFile(q) as z:
     index=json.loads(z.read('INDEX.json'))['files']
     assert not z.testzip() and len(z.namelist())==len(index)+1 and all(sha(z.read(k))==v for k,v in index.items())
    print(n,len(index),h)
 print(commit,dst)
if __name__=='__main__':
 if len(sys.argv)==1:build()
 else:desktop(Path(sys.argv[1]))
