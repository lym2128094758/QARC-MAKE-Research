"""Independent checks of exported statistics. No code from estimators imported."""
from pathlib import Path
import numpy as np,collections,json,csv,math,gzip,sys,hashlib,platform,os
H=Path(__file__).resolve().parent
R=Path(sys.argv[1]).resolve()/'runs'
assert __debug__
def p(name):return R/('QARC-NEXT-'+name)
def tab(name):
 with p(name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(name):return json.loads(p(name).read_bytes())
def records(name):
 with gzip.open(p(name)) as f:return list(map(json.loads,f))
def eq(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)
def wil(k,n):
 z=1.959963984540054;d=n+z*z;u=(k+z*z/2)/d;w=z*math.sqrt(k*(n-k)/n+z*z/4)/d
 return [u-w,u+w]
out={'python':platform.python_version(),'numpy':np.__version__,'threads':os.getenv('OPENBLAS_NUM_THREADS'),'wilson007':wil(118,2751),'wilson_anti':wil(126,188)}
for r in tab('010/evidence/visual-cells.csv'):
 for a,b in zip(wil(int(r['K']),int(r['D'])),[r['K_D_lo'],r['K_D_hi']]):eq(a,b)
l1=tab('010/evidence/l1-cells.csv')
assert len(l1)==36 and sum(int(x['unresolved_in_D']) for x in l1)==0
out['L1']=[max(float(x['max_full_graph_residual']) for x in l1),max(float(x['max_certified_gap']) for x in l1),min(float(x['min_certified_lower']) for x in l1)]
cases=collections.defaultdict(list)
for x in records('034/positions.jsonl.gz'):cases[x['g']].append(x)
prior=read('031/results.json')['m5'];n=0
for row in tab('034/actions.csv'):
 if row['truth']!='historical':continue
 g=row['group'];m=row['method'];r=cases[g]
 prob=[sum(map(sum,x['ret'][m]))/(4*len(x['ret'][m])) for x in r]
 eq(sum(prob)/len(r),row['coverage']);eq(4-sum(prob)*4/len(r),row['withdraw'])
 if m!='uniform24':eq(row['coverage'],prior[g]['methods'][m]['coverage'])
 elif 'uniform24_coverage' in prior[g]:eq(row['coverage'],prior[g]['uniform24_coverage'])
for r in tab('034/paired.csv'):
 if r['truth']!='historical' or r['control']=='uniform24':continue
 a,b=prior[r['group']]['methods'][r['control']][r['c']]['identified_outer']
 eq(a,r['lower']);eq(b,r['upper']);n+=1
assert n==90
out['M5']=n
stats=collections.Counter()
for r in tab('033/official-paired.csv'):
 a,b=float(r['lower']),float(r['upper'])
 stats['zero' if a==b==0 else 'cross' if a<0<b else 'touch' if a*b==0 else 'strict']+=1
assert stats=={'zero':12,'cross':75,'touch':3};out['supplement']=stats
tr=records('035/trace.jsonl.gz')
assert len(tr)==35700 and not any(z['wrong'] for z in tr)
for r in tab('035/strategies.csv'):
 v=[z for z in tr if z['strategy']==r['method'] and z['mode']==r['mode']]
 eq(sum(z['needed']/z['n'] for z in v)/len(v),r['mean_fraction'])
out['trajectories']=len(tr)
for r in tab('039/summary.csv'):
 with gzip.open(p('039/'+r['model']+'.csv.gz'),'rt') as f:v=list(csv.DictReader(f))
 d={x['key'] for x in v if int(x[r['method']])>0};k={x['key'] for x in v if x[r['method']]=='2'}
 d0={x['key'] for x in v if int(x['z'])>0};k0={x['key'] for x in v if x['z']=='2'}
 for key,value in dict(D=len(d),K=len(k),retain=len(k&k0),gain=len(k-k0),lost=len(k0-k),enter=len(d-d0),exit=len(d0-d),common_delta=len(k&d0)-len(k0&d)).items():assert int(r[key])==value
out['mappings']=len(tab('039/summary.csv'))
with gzip.open(p('038/paired.csv.gz'),'rt') as f:vv=list(csv.DictReader(f))
aa=collections.defaultdict(lambda:[0]*4)
for x in vv:
 j=0 if x['source']=='id-matched' else 2;aa[x['key']][j:j+2]=[int(x['K']),int(x['D'])]
a=np.array(list(aa.values()));assert a.sum(0).tolist()==[90,2754,133,2769]
theta=[];rng=np.random.default_rng(38041)
for _ in range(4000):
 w=np.bincount(rng.integers(len(a),size=len(a)),minlength=len(a));ka,da,kb,db=w@a;theta.append(ka/da-kb/db)
out['matched_ci']=np.quantile(theta,[.025,.975]).tolist()
for v,c in zip(out['matched_ci'],read('038/effect.json')['cluster_interval']):eq(v,c)
def ids(name):
 v=records('008/evidence/m6-'+name+'.jsonl.gz')
 return {x['id']:(all(t in (0,1) for t in x['single']),x['l0'] not in (0,1)) for x in v}
out['jpeg']=[]
for r in tab('008/evidence/m6-table.csv'):
 if r['quality']=='0':continue
 b=ids('q0-'+r['track']);t=ids('q'+r['quality']+'-'+r['track']);assert b.keys()==t.keys()
 u=[int(t[i][1])-int(b[i][1]) for i in b if b[i][0] and t[i][0]]
 assert len(u)==int(r['common_D']);eq(sum(u)/len(u),r['common_D_delta'])
 out['jpeg'].append([len(u),sum(u)])
print(json.dumps(out,ensure_ascii=False))
