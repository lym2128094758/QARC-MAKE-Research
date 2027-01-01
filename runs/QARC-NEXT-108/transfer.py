"""Historical development transfer; target = occurrence of a nonvoid indexed pixel, not visual absence."""
import sys,os,json,gzip,time,hashlib
from pathlib import Path
import numpy as np
from qarc_core.study import stage,table,metrics
from qarc_core.engine import *
sys.path.insert(0,str(stage(18)))
import inputs as I
def main():
 start=time.monotonic()
 axis,E=I.graph('coco')
 doc=I.read(I.ev('007B')/'graph.json')
 masks={r['id']:set(map(int,r['area'])) for r in I.lines(I.A/'QARC-NEXT-007B/masks-by-image.jsonl.gz')}
 meta=[a['label_id'] for a in doc['nodes']]
 ids,X,_=I.scores('coco','vit');data={'vit':X/I.S}
 for m in ['rn50','siglip']:
  other,Y,_=I.scores('coco',m);assert other==ids;data[m]=Y/I.S
 data['ensemble']=(data['vit']+data['siglip'])/2
 assert len(set(ids))==3998
 for m,X in data.items():
  rows=[];dest=stage(108)/(m+'.csv')
  if dest.exists() and len(dest.read_bytes().splitlines())==3999:continue
  for i,(key,s) in enumerate(zip(ids,X)):
   y={j:int(v in masks[key]) for j,v in enumerate(meta) if v is not None}
   for a,b in E:y[a]=max(y.get(a,0),y[b])
   assert len(y)==len(axis)
   rec={'id':I.token('coco',key),'pixels_positive_labels':sum(y.values())}
   for mode in ('raw','up','down','minimum','weighted','selective'):
    r=solve(s,E,8,mode);d=r['changed'];x=[v>=T for v in r['scores']]
    assert r['verified']==all(x[a]>=x[b] for a,b in E)
    g=metrics(x,y,d)
    for k,v in dict(**g,edits=len(d),residual=len(r['remaining'])).items():rec[mode+'_'+k]=v
   rows.append(rec)
  table(dest,rows);print(m,len(rows),time.monotonic()-start,flush=True)
 import csv
 out=[]
 for m in data:
  rows=list(csv.DictReader((stage(108)/(m+'.csv')).open()))
  for mode in ('raw','up','down','minimum','weighted','selective'):
   def arr(k):return np.array([int(r[mode+'_'+k]) for r in rows])
   tp,fp,fn=[arr(k).sum() for k in ('tp','fp','fn')]
   net=arr('gain')-arr('harm')
   out.append(dict(model=m,method=mode,n=len(rows),F1=round(2*tp/(2*tp+fp+fn),6),gain=arr('gain').sum(),harm=arr('harm').sum(),net=net.sum(),better=sum(net>0),worse=sum(net<0),deleted_true=arr('deleted_true').sum(),modified=sum(arr('edits')>0),residual=sum(arr('residual')>0)))
 table(stage(108)/'summary.csv',out)
if __name__=='__main__':main()
