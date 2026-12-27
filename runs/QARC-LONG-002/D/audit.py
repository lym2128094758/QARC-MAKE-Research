from pathlib import Path
import csv,hashlib,subprocess,json,re
H=Path(__file__).resolve().parent;R=H.parents[1]
def git(*args):return subprocess.check_output(['git','-c','core.quotepath=false',*args],cwd=R.parent).decode('utf8')
def write(name,fields,rows):
    with (H/name).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(fields);w.writerows(rows)
stages=[];seeds=[];math=[]
for name in sorted(R.glob('QARC-*')):
    if name.name=='QARC-LONG-002' or name.name>='QARC-NEXT-018':continue
    rel='runs/'+name.name
    listing=git('ls-tree','-r','-l','b137973','--',rel).splitlines()
    # Git object metadata only for the sealed test.
    tree=git('rev-parse','b137973:'+rel).strip()
    stages.append([name.name,len(listing),sum(int(s.split('\t')[0].split()[-1]) for s in listing),tree,git('log','-1','--format=%H','b137973','--',rel).strip()])
    for item in listing:
        info,path=item.split('\t',1)
        if name.name=='QARC-NEXT-007' or not path.endswith(('.py','.json','.md')) or int(info.split()[-1])>150000 or '/evidence/' in path:continue
        for i,line in enumerate((R.parent/path).read_text('utf8',errors='replace').splitlines()):
            if re.search(r'(?i)(seed|种子|default_rng|random_state)',line) and not re.search('key=|api|token|@|http|[A-Z]:[/\\\\]',line):
                seeds.append([path,i+1,line.strip()[:180]])
for name in ['README.md','appendix.md']:
    for i,line in enumerate((R.parent/'paper/internal-v1'/name).read_text('utf8').splitlines()):
        if re.search(r'^(?:#|\*\*(?:命题|引理|定理|证明|固定|允许))|\\tag\{',line):math.append([name,i+1,line[:96].rstrip()])
write('stages.csv',['stage','files','bytes','tree','last_commit'],stages)
write('randomness.csv',['source','line','context_not_proof_of_execution'],seeds)
write('math-index.csv',['v1','line','location'],math)
print(len(stages),'stage trees',sum(r[1] for r in stages),'entries',len(seeds),'seed references',len(math),'math locations')
