"""Does a positive clip share a labelled onset/offset across a contiguous boundary?"""
from pathlib import Path
import sys,io,zipfile,csv,collections,hashlib,re,datetime as dt
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from devices import A,reconstruct,recompute,table,write,sha
import numpy as np
arr,X,f=reconstruct();out=recompute(f)
at={a[0]:i for i,a in enumerate(arr)}
boundary={}
seconds=collections.Counter()
with zipfile.ZipFile(A/'labels_public.zip') as z:
 for n in z.namelist():
  token=sha(Path(n).stem.encode())
  if token not in at:continue
  i=at[token]
  st=re.search(r'\[(\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d)Z\]',n)
  if st:
   d=dt.datetime.strptime(st[1],'%Y-%m-%dT%H-%M-%S')+dt.timedelta(hours=8)
   seconds[int((arr[i][2]-d).total_seconds())]+=1
  else:seconds['not parsed']+=1
  labels=list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
  boundary[i]=[{r['event_label'] for r in labels if float(r[k])==val and not r['event_label'].endswith('-0') and not r['event_label'].startswith('0-')} for k,val in [('onset',0.),('offset',10.)]]
assert len(boundary)==6544
items=[];agg=[]
for tau,s in out.items():
 same_device_overlap=0;adjacent=0;boundary_hits=0;alarm_hits=0;pair_hits=0
 for j in range(13):
  ix=sorted(np.where(f==j)[0].tolist(),key=lambda v:arr[v][2])
  for i,k in zip(ix,ix[1:]):
   dt_s=(arr[k][2]-arr[i][2]).total_seconds()
   if dt_s<10:same_device_overlap+=1
   if dt_s!=10:continue
   adjacent+=1
   joint=boundary[i][1]&boundary[k][0];boundary_hits+=bool(joint)
   alarm_hits+=int(bool(joint) and (s[i]==2 or s[k]==2));pair_hits+=int(bool(joint) and s[i]==s[k]==2)
   if s[i]==s[k]==2:items.append(dict(tau=tau/100,fold=j,left=int((f[:i]==j).sum()),right=int((f[:k]==j).sum()),shared_nonunknown_end_start='|'.join(sorted(joint)),shared_nonunknown_count=len(joint)))
 agg.append(dict(tau=tau/100,overlapping_start_intervals=same_device_overlap,adjacent_pairs=adjacent,with_boundary_match=boundary_hits,some_alarm_and_match=alarm_hits,both_alarms_and_match=pair_hits))
write('continuity.json',dict(metadata_minus_filename_sgt_seconds=seconds,aggregates=agg,contiguous_positive_pairs=items))
print(seconds,agg,items)
