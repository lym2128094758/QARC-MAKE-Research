"""Map directly observed FSD tags in the admitted local manifest, without publishing filenames."""
import argparse, json, hashlib, csv
from pathlib import Path
args=argparse.ArgumentParser()
args.add_argument('--assets',type=Path,default=Path('E:/QARC-Research-Assets'))
p=args.parse_args().assets/'QARC-NEXT-010/audio-admitted-local.json'
folder=Path(__file__).resolve().parent
info=json.loads((folder/'axis.json').read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()==info['manifest_sha256']
lookup={hashlib.sha256(('QARC-LONG-001:FSD:'+r['id']).encode()).hexdigest()[:20]:r['mids'] for r in json.loads(p.read_bytes())['eval']}
data=json.loads((folder/'top4_audit.json').read_bytes())
with (folder/'observed.csv').open('w',newline='',encoding='utf8') as stream:
    w=csv.writer(stream)
    w.writerow(['u','direct_MIDs','direct_names','all_other_labels'])
    for u in sorted({r['uid'] for r in data['records']}):
        mids=lookup[u]
        w.writerow([u,';'.join(mids),';'.join(info['names'][info['mids'].index(x)] for x in mids),'unknown'])
