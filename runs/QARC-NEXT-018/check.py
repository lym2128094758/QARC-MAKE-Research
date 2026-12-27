"""Cross-read paper tables, formulas and bibliography against public aggregates only."""
import csv,math,sys,re,json,gzip,hashlib,subprocess as sp
from pathlib import Path
from collections import Counter
if not __debug__: raise RuntimeError('Assertions required')
H=Path(__file__).resolve().parent
P=H.parents[1]/'paper/internal-v2'
def get(s):
    a,b=s.split('/',1)
    if a=='007':assert b=='table-main.csv'
    return H.parent/('QARC-LONG-001' if a=='L' else 'QARC-NEXT-'+a)/'evidence'/b
def read(p):return json.loads(p.read_bytes())
def table(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def t(p):return table(get(p))
def j(p):return read(get(p))
def lines(p):
    with gzip.open(p,'rt',encoding='utf8') as f: yield from map(json.loads,f)
F=H.parent/'QARC-NEXT-016/followup'
s=(P/'README.md').read_text(encoding='utf8')
a=(P/'appendix.md').read_text(encoding='utf8')
full=s+'\n'+a
def has(*tokens):
    for x in tokens:assert x in full,x
def num(r,*keys):return tuple(int(r[k]) for k in keys)
def total(rows,*keys):return tuple(sum(int(x[k]) for x in rows) for k in keys)
def tbl(n):
    raw=re.findall(r'(?m)(?:^\|[^\n]+\|\n)+',full)
    assert len(raw)==7
    return [r.strip('|').split('|') for r in raw[n].strip().splitlines()[2:]]
def pct(x):return f'{100*float(x):.2f}%'
for r,row in zip(t('007/table-main.csv')[:3], [tbl(1)[1],tbl(1)[0],tbl(1)[2]],strict=True):
    x,n=num(r,'numerator','denominator')
    z=1.959963984540054
    m=x/n
    h=z*math.sqrt(m*(1-m)/n+z*z/(4*n*n)); den=1+z*z/n
    lo,hi=[(m+z*z/(2*n)+v*h)/den for v in (-1,1)]
    assert abs(lo-float(r['Wilson95_reference_low']))<1e-9 and abs(hi-float(r['Wilson95_reference_high']))<1e-9
    assert row[1:]==[f'{x:,}/{n:,}',pct(m),pct(lo)+' 至 '+pct(hi)]
assert j('008/formal-handoff.json')['inside_D']==dict(zip('01234',[2218,415,98,19,1]))
has('98、19、1','190 张','59 张','4.29%')
cc=t('016/confusion.csv')
assert total(cc,'N','FP','FN','raw_disagree')==(1278655,0,0,0)
assert sum(int(r['direct_only_FP']) for r in cc if float(r['actual_k'])>=3)==8306
for c,row in zip([25,136,157,79,82,89],tbl(2),strict=True):
    d,k=num(cc[c],'D','K')
    assert row[2:]==[f'{d:,}',str(k),pct(k/d)]
assert total(t('016/legacy.csv'),'N','D_lost','K_extra_common')==(445876,382,367)
v=j('016/audit.json')
assert (v['k3_design'],v['identical_groups'],v['small_exceptions'])==(85,21,382)
assert j('016/edges.json')['targeted']==6002
assert num(t('016/siglip-paired.csv')[1],'common','exit_D','enter_D','neither','lost_common','entry_K')==(169,5,2743,83,19,4)
assert num(t('016/siglip.csv')[1],'direct_exclusion','multihop_only')==(2591,235)
paired=[r for r in t('010/visual-paired.csv') if r['contrast']=='across_models_fixed_vit' and float(r['tau'])==.2]
assert {num(r,'common_D','left_K','right_K') for r in paired}=={(2264,89,3),(164,3,19)}
assert {r['model']:num(r,'N','K') for r in t('011/unique-bundles.csv') if r['family']=='fixed_vit'}=={'vit':(3000,205),'siglip':(3000,199),'oidv2':(3000,12)}
rad=table(F/'radius.csv')
assert total(rad,'N','threshold_wrong','mismatch_edge')==(163278,1343,0)
assert total([r for r in rad if r['query']=='archive-own'],'threshold_wrong')==(1102,)
assert [int(rad[i]['eligible']) for i in (2,8,3,9)]==[161,164,174,174]
has('1,278,655','8,306','6,002','445,876','2,591','235','163,278','1,343','1,102','205、199、12')
anti=j('010/anti4-summary.json')
assert num(anti,'total_distinct_images','cases','joint_feasible','joint_feasible_singleton_infeasible','structure_eligible','structural_positive','mismatches')==(2900,8700,7511,219,7292,327,0)
stats=Counter()
for r in j('011/l1-certificate-audit.json'):stats.update(r['counts'])
assert num(stats,'recorded','verified_interval','infeasible','endpoint_corrected_certificates')==(63639,46567,17072,6430)
assert all(z['counts']['max_dual_gap']==0 for z in j('011/l1-certificate-audit.json'))
z=read(H/'evidence/three.json')
assert len(z['details'])==17 and sum(x['pairs_checked'] for x in z['details'])==51 and sum(x['reachable'] for x in z['details'])==15144
assert [p[0] for p in z['details'][0]['conflicts']]==[[95,517],[367,95],[367,95,517]]
has('7,292','327','46,567','17,072','6,430','10,404','17 条必须')
assert [num(r,'query_multi','K_conflict_multi','K_lost_any') for r in t('016/multi.csv') if int(r['cell']) in [25,79,136]]==[(517,40,27),(517,4,0),(517,1,1)]
assert [num(r,'K','D') for r in t('010/ablation-cells.csv') if float(r['tau'])==.2]==[(121,2795),(102,2806),(77,2819)]
assert j('016/edges.json')['cases']==17487000
assert num(j('016/forest.json'),'events','forest_witness','with_single_deletion_loss')==(10421,10421,489)
opt=table(F/'optima.csv')
assert len(opt)==72 and sum(r['scope'].startswith('cell-') for r in opt)==69
for g,row in zip(['old601','common'],tbl(3),strict=True):
    primary=next(x for x in opt if x['graph']==g and x['scope']=='primary')
    d,k,l=num(primary,'K','max_preserved','min_loss')
    f=[r for r in table(F/'forests.csv') if r['graph']==g and r['forest']=='opt-primary']
    cells={v['cell'] for v in f}
    losses=[int(r['min_loss']) for r in opt if r['graph']==g and r['scope'][5:] in cells and r['scope'].startswith('cell-')]
    assert total(f,'new_D','new_K')==((40,4) if g=='old601' else (144,8))
    assert (len(losses),sum(z>0 for z in losses))==((24,4) if g=='old601' else (42,7))
    u=next(z for z in lines(F/'dedup.jsonl.gz') if z['graph']==g)
    assert row[1:]==[str(sum(losses)),f'{k:,}/{d:,}',f'{l}（{pct(l/d)}）',f"{u['loss']}/{u['n']:,}（{pct(u['loss']/u['n'])}）"]
assert [num(x,'K','max_preserved') for x in opt if x['scope'] in ('cell-25','plus-native')]==[(1214,1181),(121,118)]
assert [int(x['retained']) for x in table(F/'forests.csv') if x['cell']=='25' and x['forest']=='opt-primary']==[115]
assert [int(x['disjoint_pairs']) for x in table(F/'pair-bounds.csv') if x['scope']=='primary']==[30,31]
for row,r in zip(tbl(6),read(H/'cases.json')['records'],strict=True):
    assert row==[r['key'],', '.join(map(str,r['q'])),str(r['joint']),str(r['parent'])+' 到 '+str(r['child']),' 或 '.join(map(str,r['all_feasible_single_releases']))]
assert [num(r,'joint_feasible','joint_infeasible','suboptimal') for r in t('008/repair-baseline-table.csv')]==[(2824,176,0),(2824,176,452),(3905,93,0),(3905,93,476)]
g=j('005/replay-replay.json')
assert (len(g['greedy_released']),len(g['minimum_valid_sets'][0]),g['check_count'])==(4,3,256)
for row,(ds,b) in zip(tbl(4),[('old','0'),('old','1'),('coco','0'),('coco','1')],strict=True):
    v=[r for r in t('008/m5-table.csv') if r['dataset']==ds and r['retained_edit_budget']==b]
    assert row[1:]==[b]+["%.3f"%float(r['mean_withdrawn']) for r in v]
assert total([x for x in t('016/contracts.csv') if x['delta']=='0'],'N','empty_only','infeasible')==(378,9,0)
r=j('015/result.json')
assert {num(v,'N','K') for v in r['models']}=={(3907,67),(3907,124)}
assert all(x['full_cells']==0 for v in r['models'] for x in v['contracts'])
def fmt(x):
    return f'{100*float(x):+.3f}'.replace('-','−')
for row,q in zip(tbl(5),['0','90','50','20'],strict=True):
    u,v=[r for r in t('008/m6-table.csv') if r['quality']==q]
    assert row[1:4]==[f"{int(r['K'])}/{int(r['D']):,}" for r in [u,v]]+[f"{int(u['common_D']):,}"]
    if q!='0':
        assert row[4]==fmt(u['common_D_delta'])+' ['+fmt(u['ci_low'])+', '+fmt(u['ci_high'])+']'
assert num(u,'emerged','gone')==(46,18)
assert [round(float(x['paired_delta'])*100,2) for x in t('010/m6-controlled.csv') if x['query']=='fixed_clean']==[-.37,-1.26]
au=t('L/audio-conditions.csv')
assert [num(x,'K','D') for x in au if x['variant']=='0']==[(0,209),(2,213),(5,218)]
assert [num(x,'K','D') for x in au if x['variant']=='28']==[(0,219)]*3
assert j('013/verification.json')['edit_masks']['baseline_audio_edits']==7
print('PASS: six numbered tables and cohort index, individual ratios, Wilson bounds, three witness pairs, archived secondary endpoints')
head,refs=s.split('## 参考文献')
assert set(map(int,re.findall(r'(?m)^\[(\d+)\]',refs)))==set(range(1,21))
prose=re.sub(r'\$\$.*?\$\$|\$[^$\n]+\$', '', head, flags=re.S)
assert {int(i) for z in re.findall(r'\[([0-9,]+)\]',prose) for i in z.split(',') if i.isdigit()}==set(range(1,21))
assert [x['url'] for x in table(H/'links.csv')]==re.findall(r'\]\((https://[^\s]+?)\)\.',refs)
assert all(x['status']=='200' for x in table(H/'links.csv'))
for p in [P/'README.md',P/'appendix.md',*H.glob('*.md')]:
    for url in re.findall(r'\]\((?!https?://)([^)]+)\)',p.read_text(encoding='utf8')):
        assert (p.parent/url.split('#')[0]).exists(),(p,url)
for n in ('forest','eligibility','parents','bounds','seedrates','stability','wordnet','stress','speed'):
    for ext in ('svg','pdf','png'):assert (P/'figures'/(n+'.'+ext)).stat().st_size>1000
assert re.findall(r'\\tag\{(\d)\}',full)==list('12345678')
assert not any(v.count('$')%2 for v in full.splitlines() if v.strip()!='$$')
text=sp.check_output(['pdftotext','-layout',str(P/'QARC-018-zh.pdf'),'-']).decode('utf8')
pages=[p for p in text.split('\f') if p.strip()]
assert all('('+str(i)+')' in text for i in range(1,9))
for i in range(1,7):assert re.search(r'表\s*'+str(i)+r'\s',text)
assert not re.search(r'待填|待补|占位|TODO|TBD|�|——|—',full)
words='innovative|pioneering|revolutionary paradigm|transformative framework|superior|surpass|excel|remarkable|unprecedented|breakthrough performance|general-purpose|is capable of|notably|yet|yielding|at its essence|encompass|differentiate|reveal|underscore|pave the way for|highlight the potential of|profound challenges|stems from|rigid|impede'
assert not re.findall(r'\b(?:'+words+r')\b',full,re.I)
print('PASS: %d PDF pages, 8 tagged equations, 20 references, 21 HTTP 200 endpoints, local links, full-text language scan'%len(pages))

L=H.parent/'QARC-LONG-002'
assert len(tbl(0))==6
for f,expected in zip(['cell25','common','old601'],[3,33,30]):
    x=read(H/'evidence'/(f+'.json'));assert x['exact_loss']==expected==len(read(H/'evidence'/(f+'-pairs.json')))
    if f=='common':
        assert [r['U'] for r in x['rounds']]==[1200,1200,1170,1167]
        assert [r['R'] for r in x['rounds']]==[1073,1062,1166,1167]
        assert x['cut_count']==269 and len(x['rounds'][-1]['blocks'])==12
        assert sum(x['records'][i][0]==25 for i in x['rounds'][-1]['lost'])==6
assert [r['K'] for r in read(L/'C/audit.json')['results'] if r['tau']==.2 and r['mode']=='fit']==[32]+[0]*5
c=read(L/'C/audit.json')
assert (len(c['results']),c['shared']['events'],c['shared']['upper'],c['positive_units'])==(36,143,0,86)
assert num(c['results'][0],'D','Qmulti','Kmulti','Kcritical')==(984,274,13,6)
assert sum(int(r['first_loss']) for r in table(L/'C/summary.csv'))==6
assert sum(int(r['last_loss']) for r in table(L/'C/summary.csv'))==21
for r in table(L/'A/seeds.csv'):
    if all(r[k]==v for k,v in zip(('dataset','method','track','tau','metric','prefix'),('OI','crossfit5','fixed','20','KD','10'))):
        has('%.4f%% ± %.4f'%(100*float(r['mean']),100*float(r['sd'])))
b=table(L/'B/splits.csv')
for g in ['common','old601']:
    vals=[r for r in b if r['graph']==g]
    assert len(vals)==5
    for k in ['first','last','trained']:has(pct(sum(int(r[k])/int(r['K']) for r in vals)/5))
for r in table(L/'B/cluster-summary.csv'):
    if r['metric']=='extra':has(r['mean'])
for g in ['old','coco']:
    f=read(L/'F'/(g+'-summary.json'));u=f['full']['legal']
    assert u['exact']==u['greedy']
    for k in ['exact','lowest','threshold','MCM']:has(f"{u[k]:,}")
    for row in f['withdraw']:has('%.3f'%row['uniform24'])
grid=table(L/'D/grid.csv')
assert len(grid)==562 and sum(int(r['verified']) for r in grid)==113125
for arm in ['fixed','own']:
    pp=[r for r in table(L/'D/pixel.csv') if r['arm']==arm]
    assert len(pp)==10
    has('%.3f'%(-100*sum(int(r['gain'])-int(r['loss']) for r in pp)/sum(int(r['common']) for r in pp)))
with gzip.open(L/'D/real.csv.gz','rt') as f:
    rr=list(csv.DictReader(f))
assert len(rr)==6998 and total(rr,'p2_calls','enum_calls')==(1160,2734)
assert len(table(L/'D/scale.csv'))==108
assert not any(re.search('第 25 格',line) for line in s.splitlines())
assert all(any('图 '+str(i) in page or ('图'+str(i)+' ') in page for page in pages) for i in range(1,10))
assert len([p for p in pages if len(p.strip())<80])==0
print('PASS: matched cohort, new cuts, 17 certificates, clustering, WordNet, baselines, GPU, real and synthetic timing.')
