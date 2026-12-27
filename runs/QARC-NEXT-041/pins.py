from pathlib import Path
import json,hashlib,sys
H=Path(__file__).resolve().parent;R=Path(sys.argv[1]);P=R/'runs'
paths=[]
for n in ['036','037','040']:
 paths.extend(p for p in (P/('QARC-NEXT-'+n)).iterdir() if p.suffix in ['.json','.csv','.npz','.npy','.gz','.py'] and p.is_file())
for q in ['010/evidence/visual-cells.csv','010/evidence/l1-cells.csv','031/results.json','033/official-paired.csv','034/actions.csv','034/positions.jsonl.gz','034/paired.csv','035/trace.jsonl.gz','035/strategies.csv','038/paired.csv.gz','038/effect.json','039/summary.csv','008/evidence/m6-table.csv']:paths.append(P/('QARC-NEXT-'+q))
paths.extend((P/'QARC-NEXT-039').glob('*.csv.gz'));paths.extend((P/'QARC-NEXT-008/evidence').glob('m6-q*-own.jsonl.gz'));paths.extend((P/'QARC-NEXT-008/evidence').glob('m6-q*-fixed_clean.jsonl.gz'))
def dump(name):
 sha={p.relative_to(R).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
 (H/name).write_bytes((json.dumps(sha,indent=1)+'\n').encode());print(name,len(sha))
dump('input-sha.json')
paths.extend(R/p for p in json.loads((P/'QARC-NEXT-014/PLAN.json').read_bytes())['archive_sha256'])
for p in ['NEXT-014/PLAN.json','NEXT-014/evidence/per-contract.jsonl.gz','NEXT-002/evidence/images.csv','NEXT-001/evidence/asset-preflight.json','NEXT-010/evidence/audio-cells.csv','LONG-001/evidence/audio.samples.jsonl.gz','LONG-001/evidence/audio.statistics.json','NEXT-031/check.py','NEXT-032/replay.py','NEXT-032/second.py','NEXT-032/second.json']:paths.append(P/('QARC-'+p))
paths.extend(p for p in (P/'QARC-LONG-002/F').iterdir() if p.suffix in ['.gz','.json','.py'])
dump('full-sha.json')
