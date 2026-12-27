from pathlib import Path
import csv,hashlib,subprocess,json,collections,os,re
H=Path(__file__).resolve().parent;R=H.parents[1];U=Path(os.getenv('QARC_UPSTREAM','E:/QCRA/.qarc_sync'))
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(p,rows):
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def git(root,ref,n):return subprocess.check_output(['git','-C',root,'show',ref+':'+n])
def record(origin,p,b):
 text=b.decode('utf-8-sig',errors='replace') if not p.endswith(('.gz','.zip','.pdf','.png','.npz')) else ''
 return dict(origin=origin,path=p,sha256=hashlib.sha256(b).hexdigest(),size=len(b),lines=len(text.splitlines()),anchors=' / '.join(x[:85] for x in text.splitlines() if x.startswith('## '))[:500])
def main():
 src=[]
 for n in ['AGENTS.md','START_HERE.md']+['paper-MAKE-E-L0/'+j for j in ['NEXT_AUTHOR_HANDOFF_20261223.md','Revision-Risk-Audit-zh.md','Paper-Scope.md','working-v2/Experiment-Plan-v2.md','working-v2/Formula-Audit-zh.md','audit/round2/Audit-Baseline-SHA256.csv']]:
  src.append(record('CASM dfa52ae',n,git(U,'dfa52ae',n)))
 items=['README.md','AGENTS.md','tasks/NEXT_TASK.md','QARC-MAKE_科研过程与发现记录.md','runs/QARC-NEXT-011/A6-release.md']
 items+=['runs/QARC-NEXT-'+k for k in ['031','032/mainline-acceptance.csv','033','034','035','038','041','042/remaining.md','043','049','052','053/matrix.csv','054','055/remaining.md','055/decision.csv']]
 pp=subprocess.check_output(['git','-C',R,'ls-tree','-rz','--name-only','381c800','--',*items]).decode().strip('\0').split('\0')
 for p in pp:src.append(record('381c800',p,git(R,'381c800',p)))
 rows=read(R/'runs/QARC-NEXT-053/matrix.csv');prior=read(R/'runs/QARC-NEXT-032/mainline-acceptance.csv')
 assert len(rows)==len(prior)==len(set(r['原始要求'] for r in rows))==41
 gaps={1:('P01','B','反链原分数与旧输出','逐束双向延拓和连续规划','原束及四预算可追溯，原等式核对','058'),5:('P02','B','旧版逐图和退化配对','汇总复绘与同ID配对分轨','原数据生成三图并重算配对','058'),8:('B01','B','历史输入字节及输出','前缀校验、历史URL和Git对象','3024个目标摘要相符','057'),25:('B02','E','全策略共同支持位置','枚举并区分原稿、项目和替代分母','有非空共同位置及充足正负标签','060'),26:('P03','C','直接人工真值','多版本补证、双人盲核','可复核的独立真值及有效分母','059'),28:('P04','G','可定义的原质量估计量','分层图和部分识别','原质量与覆盖可估或另获变更认可','060'),30:('P05','B','独立采集及本体证据','逐设备去簇、公开具名关系','真实跨来源层级、覆盖重叠体检及原边复核','061'),40:('B03','F','独立人员、另一授权设备','隔离工作树及新虚拟环境','独立外部回执和真实签核','062')}
 out=[]
 for j,(a,r) in enumerate(zip(prior,rows),1):
  assert a['原始要求']==r['原始要求'] and a['状态']==r['032状态']
  k,t,need,new,done,n=gaps.get(j,('M%02d'%j,'','无新增要求','核对归档出处与范围',r['复核'],'056'))
  path=r['证据'];assert 'NEXT-007/' not in path
  blob=git(R,'381c800',path);assert blob
  state='NOT_APPLICABLE' if j in (4,6,20,41) else ('BLOCKED' if k[0]=='B' else 'PARTIAL' if k[0]=='P' else 'PASS')
  assert state==r['状态']
  out.append(dict(ID=k,序号=j,阶段=r[next(iter(r))],原始要求=r['原始要求'],来源文件章节=r['来源章节'],必做=r['必做'],原状态=state,已有证据=path,证据SHA256=hashlib.sha256(blob).hexdigest(),具体缺口=r['缺口与限制'],历史尝试=r['方法与配置']+'；'+r['实际规模及结果'],历史失败原因=r['本轮对照'] if t else '无待复跑失败',分类=t,新方法=new,缺失资源=need,完成条件=done,验收程序='runs/QARC-NEXT-'+n+'/',影响=r['影响完整验收']+'；'+r['本轮对照']))
 write(H/'sources.csv',src);write(H/'acceptance-baseline.csv',out)
 print('source files',len(src),'evidence nonempty',len(out),collections.Counter(x['原状态'] for x in out))
if __name__=='__main__':main()
