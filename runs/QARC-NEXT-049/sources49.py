"""Optional val-only public secondary evidence search. No media or crosswalk exported."""
import csv,hashlib,json,os,re,subprocess,sys,zipfile,time
from pathlib import Path
import collections as co
ROOT=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
DATA=ROOT/'QARC-044-055/active'
P=ROOT/'QARC-032-042/private'
H=Path(__file__).resolve().parent
URL={x+'.jsonl':'https://storage.googleapis.com/localized-narratives/annotations/'+x+'_captions.jsonl' for x in ['open_images_validation','coco_val']}
URL.update({x+'.zip':'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_'+x+'_Val_mscoco.zip' for x in ['Questions','Annotations']})
def sha(f):
 with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def run():
 DATA.mkdir(parents=True,exist_ok=True)
 for n,u in URL.items():
  p=DATA/n
  if not p.exists():
   t=time.perf_counter();q=p.with_suffix('.part')
   r=subprocess.run(['curl.exe','-fLsS','--retry','2','--connect-timeout','15','--max-time','150','-o',str(q),'-w','%{http_code}',u],capture_output=True)
   ok=not r.returncode and (zipfile.is_zipfile(q) if n.endswith('.zip') else b'image_id' in q.open('rb').readline())
   if ok:q.replace(p)
   rec=dict(source=u,seconds=round(time.perf_counter()-t,2),exit=r.returncode,status=r.stdout.decode(),ok=ok,sha256=sha(p) if ok else None)
   print(rec,flush=True)
   with (H/'source-log.jsonl').open('a') as f:print(json.dumps(rec),file=f)
 data={r['token']:r for r in json.loads((P/'crosswalk.json').read_bytes()) if r['direct_label']==''}
 assert len(data)==30
 ids={int(v['image_id']) for v in data.values() if v['dataset']=='coco'}
 names=co.defaultdict(set)
 for k,v in data.items(): names[int(v['image_id']) if v['dataset']=='coco' else v['image_id']].add(k)
 out={};details=[]
 def audit(label,items):
  total=hit=0;matches=set();linked=set()
  for iid,text in items:
   total+=1
   if iid not in names:continue
   hit+=1
   for token in names[iid]:
    linked.add(token)
    name=data[token]['name'].lower().replace('-',' ')
    if re.search(r'\b'+re.escape(name)+r's?\b',text.lower().replace('-',' ')):
     details.append([label,name,text]);matches.add(token)
  out[label]=dict(records=total,linked=hit,tasks=len(linked),exact_term_tasks=len(matches))
 raw=ROOT/'QARC-NEXT-007B/source/annotations_trainval2017.zip'
 with zipfile.ZipFile(raw) as z:
  captions=json.loads(z.read('annotations/captions_val2017.json'))['annotations']
  audit('COCO captions',((r['image_id'],r['caption']) for r in captions))
 for n in URL:
  if not (DATA/n).exists() or n.endswith('.zip'):continue
  with (DATA/n).open('rb') as f:audit(n,((int(r['image_id']) if n.startswith('coco') else r['image_id'],r['caption']) for r in map(json.loads,f)))
 sys.path.insert(0,str(P/'dep'))
 import ijson
 def stream(n):
  with zipfile.ZipFile(DATA/(n+'.zip')) as z:
   with z.open(next(m for m in z.namelist() if m.endswith('.json') and not m.startswith('__'))) as f:
    for v in ijson.items(f,n.lower()+'.item'):
     if v['image_id'] in ids:yield v
 if all((DATA/(n+'.zip')).exists() for n in ['Questions','Annotations']):
  q={v['question_id']:v for v in stream('Questions')};pairs=[]
  for v in stream('Annotations'):
   j=q.pop(v['question_id']); assert j['image_id']==v['image_id']
   pairs.append((v['image_id'],j['question']+' | '+' '.join(a['answer'] for a in v['answers'])))
  assert not q
  audit('VQA v2 (linked records only)',pairs)
  (DATA/'private-qa.json').write_text(json.dumps(pairs))
 (DATA/'private-hits.json').write_text(json.dumps(details))
 out['input_sha256']={n:sha(DATA/n) for n in URL if (DATA/n).exists()}|{'captions_zip':sha(raw)}
 (H/'source-results.json').write_text(json.dumps(out,indent=2)+'\n')
 print(out)
if __name__=='__main__':run()
