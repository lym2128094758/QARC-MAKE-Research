"""Audit the official two-level sound vocabulary and lock a site-disjoint real diagnostic."""
from pathlib import Path
import csv,hashlib,json,collections,sys,re,os
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-056-065/audio'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(n):
 with (B/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def cohort():
 z=json.loads((B/'zen.json').read_bytes());assert str(z['id'])=='8047850'
 src={r['key']:[r['checksum'],r['size']] for r in z['files'] if r['key'] in ('files.csv','metadata.csv','annotations.csv','annotated_recordings.zip')}
 for n in ['files.csv','metadata.csv','annotations.csv']:
  b=(B/n).read_bytes();assert ['md5:'+hashlib.md5(b).hexdigest(),len(b)]==src[n]
 files={r['file']:r['site'] for r in read('files.csv') if r['annotated']=='complete'}
 assert len(files)==len(set(files.values()))==141
 rows=sorted(files,key=lambda n:sha(('061-v1:'+files[n]).encode()))
 allterms=read('metadata.csv')
 allowed={(r['eBird_2021'],r['label']) for r in allterms if re.fullmatch(r'[A-Z][a-z]+ [a-z]+',r['scientific_name']) and r['label']==r['eBird_2021']+'_'+r['sound']}
 assert not set(a for a,b in allowed)&set(b for a,b in allowed)
 known={(r['eBird_2021'],r['label']) for r in allterms}
 species={a for a,b in allowed}
 axis=sorted(species|{b for a,b in allowed})
 idx={v:j for j,v in enumerate(axis)}
 loc={n:i for i,n in enumerate(rows)}
 y=np.zeros((len(files)*150,len(axis)),dtype=np.int8)
 seen=set();invalid=collections.Counter();total=out=0
 for r in read('annotations.csv'):
  if r['file'] not in files:continue
  total+=1
  assert r['clip_complete']=='TRUE'
  t=int(r['start']);assert 0<=t<300 and t%2==0 and t+2==int(r['end'])
  i=loc[r['file']]*150+t//2;seen.add(i)
  key=(r['eBird_2021'],r['label'])
  if key not in known:invalid[key]+=1
  if key[0] in species:y[i,idx[key[0]]]=1
  if key in allowed:y[i,idx[key[1]]]=1
  else:out+=1
 assert seen==set(range(len(y)))
 folds=np.repeat(np.arange(len(rows))%5,150)
 retained=[]
 for fold in range(5):
  tr=folds!=fold;count=y[tr].sum(0);support={v for v,j in idx.items() if 2<=count[j]<=tr.sum()-2}
  edges=sorted((u,v) for u,v in allowed if u in support and v in support)
  assert edges and all(np.all(y[:,idx[v]]<=y[:,idx[u]]) for u,v in edges)
  retained.append(dict(fold=fold,held_sites=int((~tr).sum()//150),nodes=len(set(sum(edges,()))),roots=len(set(u for u,v in edges)),edges=len(edges),no_cycle=True,multiparent=0,equal_training_heads=sum(np.array_equal(y[tr,idx[u]],y[tr,idx[v]]) for u,v in edges),graph=edges))
 def norm(s):return re.sub('[^0-9a-z]','',s.lower())
 oi=np.load(A/'public-rebuild-v1/predictions/vit-full/scores.npz')['names'].tolist()
 terms={r['eBird_2021']:r['common_name'] for r in allterms if r['eBird_2021'] in species}
 used={u for row in retained for u,v in row['graph']}
 overlaps=sorted(set(map(norm,oi))&{norm(terms[u]) for u in used})
 result=dict(source='https://zenodo.org/records/8047850',version=z['metadata'].get('version'),license=z['metadata']['license']['id'],files=src,
   attribution='Weldy et al. Audio tagging of avian dawn chorus recordings in California, Oregon, and Washington. CC BY 4.0.',
   scope='Exploratory diagnostic only. All complete 141 sites. Download started, labels and metadata inspected, previous projects seen; no new model fit or outcome inspected before lock. No extra data or threshold tuning.',
   relation='Directed edge from annotated eBird_2021 to the same dictionary row label; retain named binomials and exact code_sound entries only. Columns published jointly, no hand-built taxonomy. Presence measured by annotation occurrence. Unknown signals do not imply physical absence. Unlisted children excluded. A valid species token still establishes parent occupancy.',
   source_files=len(files),windows=len(y),annotation_rows=total,unmatched_pairs=[[a,b,n] for (a,b),n in sorted(invalid.items())],nonchild_annotations=out,
   parent_occupied_windows=int((y[:,[idx[a] for a in species]].sum(1)>0).sum()),polyphonic_species_windows=int((y[:,[idx[a] for a in species]].sum(1)>1).sum()),
   open_images=dict(oi_names=len(oi),active_species=len(used),matching_names=overlaps,matching_qualified_ids=0,media_overlap='Disjoint audio waves vs still images by acquisition. No proof about shared semantic concepts.'),
   folds=retained,split='Sort sites by SHA256(061-v1: + literal site column), index modulo 5, all 150 contiguous nonoverlapping two-second windows per site together. Train-only >=2 positives and >=2 unmarked both endpoints.',
   order=sha(('\n'.join(rows)).encode()),responses=sha(y.tobytes()),model='Identical to SINGA:PURA 053: 8 kHz mono, 20-band log power mean and std, train standardization, ridge lambda 1 plus unpenalized intercept. No external features. Double precision, clip and round to grid 2^-40. Sorted string axis, own highest four with stable ties.',
   endpoints='tau=.20, eps=.10, one permission. Test D and K by raw-edge bounds plus independent incident-edge check. All windows from all sites, no tuning, count per site, no independent-window inference. No inferential cross-domain claims.',
   stop='Use entire official annotated archive after publisher MD5 check. Stop on unmatched WAV or exact repeated audio across sites or prior audio. Within-record repeated windows counted and explicitly reported. Grouping by site need not imply device independence.')
 return result,rows,y,idx,folds
if __name__=='__main__':
 res=cohort()[0];p=H/'avian-lock.json'
 if p.exists():assert res==json.loads(p.read_bytes())
 else:p.write_bytes((json.dumps(res,indent=1)+'\n').encode())
 for r in res['folds']:print({k:v for k,v in r.items() if k!='graph'})
 print(res['open_images'],res['polyphonic_species_windows'],res['unmatched_pairs'],sha(p.read_bytes()))
