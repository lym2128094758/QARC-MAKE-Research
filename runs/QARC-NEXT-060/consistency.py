"""Trace original scores back to the historical reported metric, including its exact denominator."""
import sys,collections,itertools,json,hashlib,csv,gzip,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(H))
from metrics import put
def lines(n,s):return list(csv.DictReader((R/f'QARC-NEXT-{n:03}'/s).open(encoding='utf-8-sig')))
def rows(n):return list(csv.DictReader((H/n).open(encoding='utf8')))
meta={};out=[];zero=[]
def match(actual,expected):
 if not actual or actual=='NA':assert expected=='NA',(actual,expected)
 else:assert abs(float(actual)-float(expected))<1e-10,(actual,expected)
obs={(r['cell'],r['method']):r for r in rows('action.csv')}
quality={(r['cell'],r['method']):r for r in rows('quality.csv') if r['scheme']=='A'}
for r in lines(10,'evidence/m5-common.csv'):
 k=r['method'];cell='45/historic/common/'+r['model']+'/z/own/'+r['retained_delta']
 k='random50' if k=='random' else k;a=obs[cell,k];match(r['mean_withdrawn'],a['withdraw']);match(r['eligible_images'],a['n'])
 assert int(r['common_all_random'])==0
 q=quality[cell,'exact']
 match(r['common_deterministic'],float(q['neg'])+float(q['pos']))
 if k!='random50':
  q=quality[cell,k];match(r['micro_f1'],q['known_f1']);match(r['evaluable_map_mids'],q['ap_classes']);match(r['mapped_AP'],q['known_map'])
 out.append(dict(source='010',cell=cell,method=k,withdraw=r['mean_withdrawn'],old_det_known=r['common_deterministic'],old_common53=r['common_all_random'],old_det_f1=r['micro_f1'] or 'NA',old_det_map=r['mapped_AP'] or 'NA'))
for r in lines(34,'actions.csv'):
 if r['truth']!='historical':continue
 ds,m,b=r['group'].split('/');cell='45/historic/'+('old601' if ds=='old' else ds)+'/'+m+'/z/own/'+b
 k=r['method'];a=obs[cell,k]
 for key in ['withdraw','coverage','empty']:match(r[key],a[key])
for r in lines(43,'results.csv'):
 a=obs['45/transfer043/old601/vit/z/own/'+r['delta'],r['control']]
 for key in ['withdraw','coverage','empty']:match(r[key],a[key])
for model in ['rn','siglip','oidv2']:
 for r in lines(51,'rn-summary.csv' if model=='rn' else model+'-cells.csv'):
  axis='common' if model=='oidv2' else 'old601' if r['ds']=='oi' else 'coco'
  cell='/'.join(['51',r.get('group','A'),axis,model,r.get('cal','z'),r['family'],'1'])
  count=int(r.get('K',r.get('rnK')))
  assert count==int(obs.get((cell,'exact'),{'n':0})['n'])
  if not count:zero.append(dict(cell=cell,eligible=int(r.get('D',r.get('rnD'))),alerts=count,mask='NO_EVENT'))
for r in lines(53,'audio/space.csv'):
 if not int(r['K']):zero.append(dict(cell='audio/'+r['model']+'/'+r['tau'],eligible=r['D'],alerts=0,mask='NO_EVENT'))
for n,f in [(10,'evidence/m5-common.csv'),(34,'actions.csv'),(43,'results.csv'),(51,'rn-summary.csv'),(51,'siglip-cells.csv'),(51,'oidv2-cells.csv'),(53,'audio/space.csv')]:
 p=R/f'QARC-NEXT-{n:03}'/f;meta[p.relative_to(R).as_posix()]=hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
put('checks-inputs.csv',[dict(path=k,sha256_lf=v) for k,v in meta.items()])
put('oldcheck.csv',out);put('no-events.csv',zero)
print('PASS 010,034,043,051 and zero cells',len(out),len(zero))
