"""De-identified sensor/time diagnostics. Requires local SINGA:PURA metadata only for original ordering."""
from pathlib import Path
import csv,datetime as dt,hashlib,itertools,json,gzip,zipfile,io,sys,collections,os,re
import numpy as np
from scipy.stats import binomtest
from scipy.spatial.distance import cdist
H=Path(__file__).resolve().parent;R=H.parent;O=R/'QARC-NEXT-053/audio'
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-044-055/audio'
B=A.parents[1]/'QARC-056-065/audio'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(n,x):
 p=H/n;data=(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode()
 if '--check' in sys.argv:assert json.loads(data)==read(p),n
 else:p.write_bytes(data)
def table(n,rows):
 a=io.StringIO(newline='');w=csv.DictWriter(a,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
 p=H/n
 if '--check' in sys.argv:assert p.read_text(encoding='utf8')==a.getvalue(),n
 else:p.write_bytes(a.getvalue().encode())
def reconstruct():
 spec=read(O/'independent-plan.json');entry=read(O/'admission.json')
 for f in ['labels_public.zip','labelled_metadata_public.csv','Readme.md']:
  assert hashlib.md5((A/f).read_bytes()).hexdigest()==spec['md5'][f]
 assert sha((A/'features.npz').read_bytes())==entry['feature_sha256']
 records={}
 with (A/'labelled_metadata_public.csv').open(encoding='utf-8-sig') as f:
  for row in csv.DictReader(f):
   assert row['timezone']=='SGT'
   records[Path(row['filename']).stem]=(row['sensor_id'],dt.datetime(*(int(row[x]) for x in ['year','month','date','hour','minute','second'])))
 allowed=set(read(O/'metadata.json')['codes'])|{f'{j}-0' for j in range(14)}|{f'0-{j}' for j in range(5)}
 arr=[]
 with zipfile.ZipFile(A/'labels_public.zip') as z:
  for n in z.namelist():
   key=Path(n).stem
   if not n.endswith('.csv') or key not in records:continue
   fields={r['event_label'] for r in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig')))}
   if fields and fields<=allowed:arr.append((sha(key.encode()),*records[key],fields))
 arr.sort()
 assert len(arr)==6544 and sha(('\n'.join(z[0] for z in arr)).encode())==entry['order_hash']
 g={v:i for i,v in enumerate(sorted(set(x[1] for x in arr),key=lambda x:sha(('053:'+x).encode())))}
 with np.load(A/'features.npz') as z:
  assert np.array_equal(z['folds'],[g[item[1]] for item in arr])
  return arr,z['X'],z['folds']
def recompute(folds):
 records=read(O/'singapore.json');p=O/'singapore.json.gz'
 assert sha(p.read_bytes())==records['scores']
 a=json.load(gzip.open(p));out={}
 for t in [15,20,30]:
  status=np.zeros(len(folds),np.int8)
  for z in a:
   ix=np.where(folds==z['fold'])[0];ax=z['axis'];edges=[(ax.index(v.split('-')[0]),j) for j,v in enumerate(ax) if '-' in v]
   S=25<<40;T=S*t//100
   ref=next(r for r in records['per_fold'] if r['fold']==z['fold'] and r['tau']==t/100)
   assert z['train']+len(ix)==len(folds) and len(ix)==len(z['scores'])==ref['N']
   for i,x in zip(ix,z['scores']):
    q=set(sorted(range(len(x)),key=lambda j:(-x[j],ax[j]))[:4]);flags=[];ok=True
    for u,v in edges:
     gap=x[v]-x[u]-S//10
     if gap>2*T:ok=False;break
     if gap>T*((u not in q)+(v not in q)):flags.append({u,v}&q)
    if ok:status[i]=2 if flags and not set.intersection(*flags) else 1
   assert np.flatnonzero(status[ix]==2).tolist()==ref['events'] and int((status[ix]>0).sum())==ref['D']
  out[t]=status
 return out
def ci(k,n):
 if not n:return [None,None]
 z=binomtest(k,n).proportion_ci(.95,'exact');return [float(z.low),float(z.high)]
def evaluate():
 arr,X,f=reconstruct();out=recompute(f);dates=[r[2] for r in arr]
 sdev=[];timing=[];events=[];agg=[];byday=[]
 for t,s in out.items():
  K=int((s==2).sum());D=int((s>0).sum());pos=np.flatnonzero(s==2);folds=sorted(set(f.tolist()));den=[];nums=[]
  for g in folds:
   sub=s[f==g];d=int((sub>0).sum());k=int((sub==2).sum());lo,hi=ci(k,d)
   sdev.append(dict(tau=t/100,fold=g,N=len(sub),D=d,K=k,rate=k/d,cp_low=lo,cp_high=hi,remove_D=D-d,remove_K=K-k,remove_rate=(K-k)/(D-d)))
   den.append(d);nums.append(k)
  rng=np.random.default_rng(61061);v=rng.integers(len(folds),size=(20000,len(folds)));dist=np.array(nums)[v].sum(1)/np.array(den)[v].sum(1)
  pred=sum(x>0 for x in nums)
  ranks=sorted((int(f[i]),dates[i]) for i in pos)
  pseudo={}
  for gap in [10,60,300,1800,3600,21600,86400]:
   pseudo[str(gap)]=1+sum(a!=b or (y-x).total_seconds()>gap for (a,x),(b,y) in zip(ranks,ranks[1:]))
  common={};counts={}
  for i in range(len(s)):
   k=int(f[i]),dates[i].date();common.setdefault(k,[]).append(s[i])
  for key,x in common.items():
   z=np.asarray(x);counts[key]=(int((z>0).sum()),int((z==2).sum()))
  for i in pos:
   adj=sorted(((abs((dates[i]-dates[j]).total_seconds()),j) for j in pos if f[i]==f[j] and i!=j))
   events.append(dict(tau=t/100,fold=int(f[i]),idx=int((f[:i]==f[i]).sum()),six_hours=dates[i].hour//6,nearest_positive_seconds=int(adj[0][0]) if adj else None,shared_annotated_fine=len(arr[i][3]&arr[adj[0][1]][3]) if adj else None))
  agg.append(dict(tau=t/100,N=len(s),D=D,K=K,rate=K/D,devices_with_event=pred,device_CP=ci(pred,len(folds)),macro_device=np.mean(np.array(nums)/np.array(den)),device_bootstrap=np.quantile(dist,[.025,.975]).tolist(),zero_resamples=int((dist==0).sum()),sensor_days=len(counts),positive_sensor_days=sum(k>0 for d,k in counts.values()),max_events_in_sensor_day=max(k for d,k in counts.values()),exclusion_range=[min(row['remove_rate'] for row in sdev if row['tau']==t/100),max(row['remove_rate'] for row in sdev if row['tau']==t/100)],chain_counts_seconds=pseudo))
  for name,pred in [('six_hours',lambda x:x.hour//6),('month',lambda x:x.month)]:
   for k in sorted({pred(d) for d in dates}):
    ii=[i for i,d in enumerate(dates) if pred(d)==k];a=s[ii]
    timing.append(dict(tau=t/100,group=name,value=k,N=len(ii),D=int((a>0).sum()),K=int((a==2).sum()),devices=len(set(f[ii])),event_devices=len(set(f[np.array(ii)[a==2]]))))
 table('sensors.csv',sdev);table('periods.csv',timing);table('times.csv',events);write('concentration.json',agg)
 print('PASS independent masks',len(sdev),len(events),agg[1])
if __name__=='__main__':evaluate()
