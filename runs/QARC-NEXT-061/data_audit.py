"""Check if the published annotation summary is a machine-reproducible filtering rule."""
from pathlib import Path
import sys,csv,json,collections
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
from preregister import read
from devices import write
f=read('files.csv');v={z['file'] for z in f if z['annotated']=='complete'}
r=read('annotations.csv');a=[z for z in r if z['file'] in v]
c=collections.Counter(z['label'] for z in a)
def stats(rows):
 return dict(files=len(set(r['file'] for r in rows)),windows=len(set((r['file'],r['start']) for r in rows)),rows=len(rows),labels=len(set(r['label'] for r in rows)),unique_rows=len(set((r['file'],r['start'],r['end'],r['eBird_2021'],r['label']) for r in rows)),clip_complete=collections.Counter(r['clip_complete'] for r in rows))
result=dict(record_summary=[141,39717,118],all_annotations_file=stats(r),complete_file_subset=stats(a),without_complete=stats([r for r in a if r['label']!='complete']),without_empty_or_complete=stats([r for r in a if r['label'] not in ('complete','empty')]),all_meta=collections.Counter(z['annotated'] for z in f),metadata_totals=sum(int(r['n_annotations'] or 0) for r in read('metadata.csv')))
write('counts.json',result)
print(result)
