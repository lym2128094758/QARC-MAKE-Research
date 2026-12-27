"""Second reconstruction from actions on label identities. No imports of the audited programs."""
import csv, numpy as np, gzip,json,hashlib,sys,itertools,random,collections,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
def doc(p):return json.loads(p.read_bytes())
def rows(p):
 with gzip.open(p) as f:yield from map(json.loads,f)
def csvrows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def hashstr(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def raw():
 for name,h in doc(R/'QARC-NEXT-014/PLAN.json')['archive_sha256'].items():
  p=R.parent/name
  assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  if 'LONG' in name:continue
  ds='common' if 'common' in name else p.name.split('-')[0]
  for row in rows(p):
   q=row.get('q',row.get('query'));b=row.get('delta',row.get('budget'));m=row.get('model','vit')
   u=hashstr('QARC-LONG-001:'+ds+':'+row['id'])
   yield (ds,m,b,u),q,row
def run(base):
 prev=doc(R/'QARC-NEXT-031/results.json')
 ref={(x['dataset'],x['model'],x['delta'],x['u']):x for x in rows(R/'QARC-NEXT-014/evidence/per-contract.jsonl.gz')}
 targets=collections.defaultdict(set);groups=collections.defaultdict(list);imgs=set();axis=set();changed=0;known=collections.Counter();missed=0;common=0
 for key,q,row in raw():
  ds,m,b,u=key;r=ref.pop(key);imgs.add(('coco' if ds=='coco' else 'OI',row['id']));axis.add((ds,u))
  changed+=q!=sorted(q)
  pol=row.get('results',row.get('policies'));acts=[pol[k] for k in ['exact','lowest','violation']]+pol['random']
  assert len(acts)==53 and all(x['status']=='feasible' and set(x['removed'])<=set(q) and len(x['displayed'])==4-len(set(x['removed'])) for x in acts)
  keep=[set(q).difference(x['removed']) for x in acts]
  common+=len(set.intersection(*keep));assert not set.intersection(*keep) and r['full']==0
  assert sorted(q)==r['q']
  bits=[r['deterministic'][k] for k in ['exact','lowest','violation']]+r['random_masks']
  assert all({v for j,v in enumerate(sorted(q)) if x & 2**j}==kept for x,kept in zip(bits,keep))
  missed+=sum({v for j,v in enumerate(q) if x & 2**j}!=kept for x,kept in zip(bits,keep))
  rec=[]
  for v in q:
   y=row['labels'][str(v)];known[y]+=1
   a={1:1,0:0,-1:-1,'direct_positive':1,'explicit_negative':0,'unknown':-1,'ancestor_implied':-1,'unannotated':-1}[y]
   counts=[50*int(v in k) for k in keep[:3]]+[sum(v in k for k in keep[3:])]
   j=r['q'].index(v)
   assert a==r['labels'][j] and counts[3]==r['retained_in_random_draws'][j]
   rec.append((a,*counts))
   if a==-1:
    targets['all'].add((ds,u,v))
    for i,method in enumerate(['lowest','violation','random50'],2):
     if counts[0]!=counts[i-1]:targets[method].add((ds,u,v))
  groups[f'{ds}/{m}/{b}'].append((u,rec))
 assert not ref
 comps=collections.Counter();deltas=[]
 for g,items in groups.items():
  a=prev['m5'][g];assert len(items)==a['images']==len(set(u for u,r in items))
  # Preserve 014 file order only for replicating bootstrap draws.
  lookup=dict(items);order=[r['u'] for r in rows(R/'QARC-NEXT-014/evidence/per-contract.jsonl.gz') if f"{r['dataset']}/{r['model']}/{r['delta']}"==g]
  ar=np.array([lookup[u] for u in order]);y=ar[:,:,0]
  assert [(y==j).sum() for j in (1,0,-1)]==[a[x] for x in ['positive','negative','unknown']]
  rng=random.Random(31001);n=len(items)
  weights=np.asarray([np.bincount(rng.choices(range(n),k=n),minlength=n) for _ in range(2000)],float)/n
  for i,name in enumerate(['exact','lowest','violation','random50'],1):
   p=ar[:,:,i];out=a['methods'][name]
   assert abs(p.mean()/50-out['coverage'])<1e-12
   for k,v in zip(['positive','negative','unknown'],[1,0,-1]):
    val=out['retain_'+k]
    assert val is None if not (y==v).any() else abs(val-p[y==v].mean()/50)<1e-12
   if i==1:continue
   for c in (.5,1,2):
    ans=[]
    for r in ar:
     losses=[sum(((50-slot[1])-(50-slot[i]) if truth else c*(slot[1]-slot[i])) for slot,truth in zip(r,ys))/200 for ys in itertools.product(*[([0,1] if v[0]<0 else [v[0]]) for v in r])]
     ans.append([min(losses),max(losses)])
    pt=np.mean(ans,axis=0);ci=np.percentile(weights@np.array(ans),[2.5,97.5],axis=0)
    deltas.extend([np.max(abs(pt-out[str(c)]['identified_outer'])),np.max(abs(ci-out[str(c)]['endpoint_percentiles_rows_025_975']))])
    comps['zero' if all(pt==0) else 'cross' if pt[0]<0<pt[1] else 'other']+=1
 assert max(deltas)<1e-12
 for k,units in targets.items():assert dict(collections.Counter(x[0] for x in units))==prev['annotation'][k]
 a={Path(r['path']).stem:r['sha256'] for r in csvrows(base) if r['scope']=='primary_sample_image'}
 b={r['ImageID']:r['sha256'] for r in csvrows(R/'QARC-NEXT-002/evidence/images.csv')}
 pairs=[(i,v,b[i]) for i,v in sorted(a.items()) if i in b]
 assert len(a)==len(b)==3000 and len(pairs)==prev['legacy']['same_id'] and sum(l==r for i,l,r in pairs)==prev['legacy']['same_id_and_bytes']
 aud=list(rows(R/'QARC-LONG-001/evidence/audio.samples.jsonl.gz'))
 orig=[r for r in aud if not r['g']];pos={r['u'] for r in orig if r['k']};outside={r['u'] for r in orig if r['c'] and not r['rain']}
 assert not outside&pos and len(outside)==prev['audio']['outside_n'] and len(pos)==prev['audio']['unique_original']
 for j,variant in enumerate(prev['audio']['deletions']):
  for t in range(3):
   v=[r for r in aud if r['g']==j and r['t']==t]
   assert len(v)==len(set(r['u'] for r in v))==219 and sum(r['k'] for r in v)==variant['K'][t]
   assert len({r['u'] for r in orig if r['t']==t and r['k']}-{r['u'] for r in v if r['k']})==variant['lost'][t]
 out=dict(contracts=sum(map(len,groups.values())),images=len(imgs),axis_images=len(axis),changed_order=changed,wrong_decodings_without_sort=missed,common=common,source_label_codes={str(k):v for k,v in known.items()},groups=len(groups),comparisons=comps,max_error=float(max(deltas)),queue={k:len(v) for k,v in targets.items()},axis_blind_images=len(set(x[:2] for x in targets['violation'])),blind_by_axis=prev['annotation']['violation'],old_same=len(pairs),old_exact=sum(l==r for i,l,r in pairs),audio=len(pos),outside=len(outside),audio_rows=len(aud))
 print(out);return out
if __name__=='__main__':
 assert __debug__
 Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2),encoding='utf8')
