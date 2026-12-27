"""Cross-version evidence without mutating the earlier fit."""
from pathlib import Path
import sys,csv,collections,itertools,json,hashlib
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from version import version,read,B
from devices import write
d,info=version()
def ts(n):
 with (B/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='\t'))
base={r['file'] for r in read('files.csv') if r['annotated']=='complete'}
new={r['file'] for r in ts('acoustic_files.tsv') if r['annotated']=='complete'}
m=read('metadata.csv');k=ts('annotation_metadata.tsv')
def terms(v):return {(r['eBird_2021'],r['label']) for r in v}
def events(rows):
 out=collections.defaultdict(set)
 for r in rows:
  if r['file'] in base&new:out[r['file'],r['start']].add((r['eBird_2021'],r['label']))
 return out
a=events(read('annotations.csv'));b=events(ts('acoustic_annotations.tsv'))
u=set(a)|set(b)
lock=json.loads((H/'avian-lock.json').read_bytes())
active=set((p,q) for fold in lock['folds'] for p,q in fold['graph'])
species={p for p,q in active}
def pairs(x):return x&active
def parents(x):return {i for i,j in x}&species
diag=dict(record=str(d['id']),source='https://zenodo.org/records/10895837',version=d['metadata']['version'],md5={n:info[n]['checksum'] for n in ['acoustic_files.tsv','acoustic_annotations.tsv','annotation_metadata.tsv','annotated_recordings.zip']},sameMedia=True,files=[len(base),len(new),len(base&new)],old_dictionary_only=len(terms(m)-terms(k)),new_dictionary_only=len(terms(k)-terms(m)),num_windows=[len(a),len(b),len(u)],different_annotation_sets=sum(a[i]!=b[i] for i in u),active_child_set_diff=sum(pairs(a[i])!=pairs(b[i]) for i in u),active_parent_set_diff=sum(parents(a[i])!=parents(b[i]) for i in u),missing_active_edges=sorted(active-terms(k)),active_edges=len(active),dictionary_differences=sorted(terms(m)^terms(k)))
write('versions.json',diag)
print({k:v for k,v in diag.items() if k not in ['md5','dictionary_differences']})
