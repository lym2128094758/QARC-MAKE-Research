"""No score access. Literal token overlap is never a semantic alignment."""
from pathlib import Path
import sys,collections,re,json,csv,itertools,gzip,hashlib,tarfile
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from devices import table,read,A,B,O,R,write
def norm(x):return re.sub(r'[^a-z0-9]','',x.lower())
def vocab():
 a=read(R/'QARC-NEXT-036/axis.json');b=read(R/'QARC-NEXT-037/cohort.json');c=read(H/'avian-lock.json')
 graphs={}
 graphs['FSD']=(dict(zip(a['mids'],a['names'])),list(map(tuple,a['edges'])))
 graphs['NY']=({k:b['names'][k] for k in b['axis']},list(map(tuple,b['edges'])))
 readme=(A/'Readme.md').read_text(encoding='utf-8-sig')
 assert hashlib.md5((A/'Readme.md').read_bytes()).hexdigest()==read(O/'independent-plan.json')['md5']['Readme.md']
 k=readme.split('Their organisation is as follows:')[1].split('Classes marked')[0]
 named={}
 for line in k.splitlines():
  match=re.findall(r'(\d+)\. ([a-zA-Z/ -]+)',line)
  if not match:continue
  if len(match)==2:
   group,label=match[0]
   named[group]=label.strip()
  i,name=match[-1];named[group+'-'+i]=name.strip()
 scores=json.load(gzip.open(O/'singapore.json.gz'));active=set(k for r in scores for k in r['axis'])
 assert active<=set(named) and len(active)==48
 graphs['SG']=({k:named[k] for k in sorted(active)},[(k.split('-')[0],k) for k in sorted(active) if '-' in k])
 data=list(csv.DictReader((B/'metadata.csv').open(encoding='utf-8-sig')))
 edges=sorted(set(tuple(e) for p in c['folds'] for e in p['graph']))
 nam={}
 for u,v in edges:
  row=next(r for r in data if (r['eBird_2021'],r['label'])==(u,v))
  nam[u]=row['common_name'];nam[v]=nam[u]+' '+row['sound']
 graphs['WA']=(nam,edges)
 rows=[];details={};collisions=[]
 for key,(names,e) in graphs.items():
  assert len(e)==len(set(e)) and all(u in names and v in names for u,v in e)
  anc=collections.defaultdict(set);children=collections.defaultdict(set)
  for u,v in e:anc[v].add(u);children[u].add(v)
  q=[x for x in names if not anc[x]];roots=len(q);parents=sum(len(p)>1 for p in anc.values())
  for x in q:
   for y in children[x]:
    anc[y].remove(x)
    if not anc[y]:q.append(y)
  assert len(q)==len(names)
  details[key]=dict(n=len(names),edges=len(e),roots=roots,multiple=parents,DAG=True)
 for key,l in itertools.combinations(graphs,2):
  u,eu=graphs[key];v,ev=graphs[l]
  n1={norm(s) for s in u.values()};n2={norm(s) for s in v.values()}
  same=set(u)&set(v);edge_match=set(eu)&set(ev)
  en1={(norm(u[a]),norm(u[b])) for a,b in eu};en2={(norm(v[a]),norm(v[b])) for a,b in ev}
  rows.append(dict(source1=key,source2=l,shared_raw_tokens=len(same),shared_normalized_names=len(n1&n2),shared_normalized_names_list='|'.join(sorted(n1&n2)),same_raw_edge_tokens=len(edge_match),same_normalized_edges=len(en1&en2),both_token_and_name_nodes=sum(norm(u[k])==norm(v[k]) for k in same),both_token_and_name_edges=sum(norm(u[a])==norm(v[a]) and norm(u[b])==norm(v[b]) for a,b in edge_match)))
  for k in sorted(same):collisions.append(dict(pair=key+'-'+l,code=k,A=u[k],B=v[k],literal_equal=int(norm(u[k])==norm(v[k]))))
 table('ontology.csv',rows);table('same-code.csv',collisions)
 p=A.parents[1]/'QARC-NEXT-004/external/sonyc-annotations.csv'
 with p.open(encoding='utf8') as f:old={r['audio_filename']:(r['year'],r['sensor_id'],r['split']) for r in csv.DictReader(f) if r['split'] in ('train','validate')}
 with tarfile.open(A.parents[1]/'QARC-032-042/audio/audio-0.tar.gz','r|gz') as z:
  subset=[old[Path(t.name).name] for t in z if Path(t.name).name in old]
 assert len(subset)==973
 with (A/'labelled_metadata_public.csv').open(encoding='utf-8-sig') as f:sg={r['sensor_id'] for r in csv.DictReader(f)}
 detail=dict(graphs=details,NY_prior_record_years=collections.Counter(a for a,b,c in subset),NY_prior_sensor_count=len({b for a,b,c in subset}),sg_ny_literal_device_token_intersection=len(sg&{b for a,b,c in subset}),NY_train_val_sensor_intersection=len({b for a,b,c in subset if c=='train'}&{b for a,b,c in subset if c=='validate'}))
 write('graphs.json',detail);print(detail)
if __name__=='__main__':vocab()
