"""Rebuild v1 aggregate figures without inferring old pairings. Separate same-ID and historical layers."""
import sys,json,csv,gzip,math,random,itertools,collections,os,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
H=Path(__file__).resolve().parent
def load(n):return json.loads((H/n).read_bytes())
def write(n,r,check):
 import io
 f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
 if check:assert (H/n).read_text()==f.getvalue().replace('\r\n','\n')
 else:(H/n).write_bytes(f.getvalue().encode())
def prep():
 A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));W=A/'QARC-056-065/same-id'
 for n in ['step0_confirm_results','rn50_eval_results','m6_extended_results','m5_eval_results']:
  (H/(n+'.json')).write_bytes((W/(n+'.json')).read_bytes())
 (H/'historical.json').write_bytes((H.parents[1]/'phase0/historical_tables.json').read_bytes())
 z=np.load(W/'scores601_crossfit_1000.npz');idx={n:i for i,n in enumerate(z['ids'])};mid={n:i for i,n in enumerate(z['mids'])}
 lab={}
 with (A/'QARC-032-042/A0/papers/validation-annotations-human-imagelabels-boxable.csv').open(encoding='utf8') as f:
  for r in csv.DictReader(f):
   if r.get('ImageID') in idx and r.get('LabelName') in mid:lab[idx[r['ImageID']],mid[r['LabelName']]]=int(r['Confidence'])
 with gzip.GzipFile(str(H/'labels.gz'),'wb',mtime=0) as f:f.write(json.dumps([[i,j,v] for (i,j),v in sorted(lab.items())]).encode())
def quality():
 z=load('m5_eval_results.json');X=np.load(H/'clean.npz')['scores'];L=np.full(X.shape,-1,np.int8)
 for i,j,v in json.load(gzip.open(H/'labels.gz')):L[i,j]=v
 T=np.argsort(-X,axis=1)[:,:4];pred=np.zeros(X.shape,bool);pred[np.arange(len(X))[:,None],T]=1
 M=json.load(gzip.open(H/'m4.json.gz'));rng=random.Random(2027)
 columns=[(j,np.where(y>=0)[0]) for j,y in enumerate(L.T) if 1 in y and 0 in y]
 print('support known,positive,negative,classes',int((L>=0).sum()),int((L==1).sum()),int((L==0).sum()),len(columns))
 def measures(mapping):
  pred2=pred.copy();X2=X.copy()
  for i,rem in mapping.items():
   pred2[i,rem]=False;X2[i,rem]=-1e9
  tp=(pred2&(L==1)).sum();fp=(pred2&(L==0)).sum()
  ap=[]
  for j,ix in columns:
   y=L[ix[np.argsort(-X2[ix,j],kind='stable')],j];a=np.flatnonzero(y==1)+1;ap.append(np.mean(np.arange(1,len(a)+1)/a))
  return (2*tp/(tp+fp+(L==1).sum()),np.mean(ap))
 base=measures({})
 for t,row in z.items():
  pm=[{} for _ in range(52)]
  for i,tau,q,anti,old,new in M:
   if tau!=float(t):continue
   # At most one further edit. Feasibility of all subsets via direct edge interval propagation.
   x=X[i].astype(float);g=graph;ok={}
   def valid(fixed):
    lo=np.maximum(x-tau,0);hi=np.minimum(x+tau,1)
    for v in fixed:lo[v]=hi[v]=x[v]
    for u,v in g:hi[v]=min(hi[v],hi[u]+.1)
    return np.all(lo<=hi+1e-12)
   sets=[frozenset(o) for k in range(5) for o in itertools.combinations(q,k)]
   validset={a:valid(a) for a in sets}
   for s in sets:ok[s]=validset[s] or any(validset[s-{v}] for v in s)
   best=max((s for s in sets if ok[s]),key=lambda s:(len(s),sum(X[i,j] for j in s)))
   pm[0][i]=sorted(set(q)-best)
   for c in range(1,52):
    order=q.copy()
    if c==1:order.sort(key=lambda j:x[j])
    else:rng.shuffle(order)
    a=set(q)
    for v in order:
     if ok[frozenset(a)]:break
     a.remove(v)
    pm[c][i]=sorted(set(q)-a)
  values=np.array([measures(m) for m in pm]);err=[]
  for n,items,scores in [('no_withdrawal',[],base),('our',pm[:1],values[0]),('low',pm[1:2],values[1]),('rand',pm[2:],values[2:].mean(0))]:
   if items:
    lens=[len(r) for a in items for r in a.values()];err.append(abs(np.mean(lens)-row['withdrawal_mean'][n]))
    cov=np.mean([any(L[i,j]>=0 for j in T[i] if j not in a[i]) for a in items for i in a]);err.append(abs(cov-row['remaining_label_precision'][n]['bundle_coverage']))
   for j,metric in enumerate(['f1','map']):err.append(abs(scores[j]-row[metric][n]))
  print('M5',t,len(pm[0]),'max abs error',max(err),flush=True);assert max(err)<1e-10
def wilson(k,n):
 p=k/n;z=1.96;v=1+z*z/n;c=(p+z*z/(2*n))/v;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/v;return c-r,c+r
def stats(check):
 old=load('historical.json');m6=load('m6_extended_results.json')['levels'];step=load('step0_confirm_results.json');rn=load('rn50_eval_results.json')
 cells=list(csv.DictReader((H/'conditions.csv').open()));flags=np.load(H/'flags.npz');pairs=[];rates=[]
 for r in cells:
  c,f,t=r['level'],r['family'],r['tau'];v=str(int(t)/100);n,k=int(r['D']),int(r['K'])
  d,y,w=np.unpackbits(flags[c+'_'+f+'_'+t],axis=1,count=3000).astype(bool)
  assert d.sum()==n and y.sum()==k and w.sum()==int(r['corrected']) and not (y&~d).any()
  if c=='RN50':
   if f=='fixed':continue
   target=rn[v]
  else:
   key='clean' if c=='ViT' else 'JPEG QF='+c if c.isdigit() else c
   target=m6[key]['l0' if f=='own' else 'fixed_query_l0'][v]
   if c=='ViT':assert [step['l0'][v][j] for j in ['den','hid']]==[n,k]
  assert (n,k)==(target['den'],target['hid']),(r,target)
  if c in ('ViT','RN50'):
   if f!='own':continue
   h=next(z for z in old['L0'] if c in z[0] and float(z[1])==float(v));a,b=map(int,h[2].replace(',','').split('/'))
   for cohort,num,den in [('v1',a,b),('same-ID',k,n)]:
    l,u=wilson(num,den);rates.append(dict(model=c,tau=t,cohort=cohort,K=num,D=den,rate=num/den,lo=l,hi=u))
   continue
  a,b,_=np.unpackbits(flags['ViT_own_'+t],axis=1,count=3000).astype(bool);both=d&a
  up=int((both&y&~b).sum());down=int((both&~y&b).sum());m=int(both.sum())
  p=binomtest(up,up+down).pvalue if up+down else 1.
  pairs.append(dict(level=c,query=f,tau=t,K=k,D=n,common=m,up=up,down=down,delta=(up-down)/m,p_exact=p,own_only_D=int((d&~a).sum()),clean_only_D=int((a&~d).sum())))
 write('pairs.csv',pairs,check);write('rates.csv',rates,check)
 assert len(pairs)==66 and len(rates)==12 and sum(int(z[2].split('/')[0]) for z in old['L0'][:3])==240
 print('PASS M6 paired',len(pairs),'rates',len(rates))
if __name__=='__main__':
 assert __debug__
 if '--prepare' in sys.argv:prep()
 E=json.load(gzip.open(H/'control.json.gz'))['edges'];deg=collections.Counter(v for u,v in E);q=[v for v in range(601) if not deg[v]];graph=[]
 for u in q:
  for a,v in E:
   if a==u:
    graph.append((a,v));deg[v]-=1
    if deg[v]==0:q.append(v)
 assert len(graph)==len(E)
 stats('--check' in sys.argv);quality()
