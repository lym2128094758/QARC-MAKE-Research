"""Only Freesound IDs, no downloaded ESC media."""
from pathlib import Path
import argparse,csv,hashlib,json
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,default=Path('E:/QARC-Research-Assets'))
a=p.parse_args().assets
f=a/'QARC-032-042/audio/esc50.csv'
d=json.loads((a/'QARC-NEXT-010/audio-admitted-local.json').read_bytes())
r=list(csv.DictReader(f.open(encoding='utf8')))
ids={s['src_file'] for s in r}
print('ESC-50 metadata',hashlib.sha256(f.read_bytes()).hexdigest(),len(r),'unique sources',len(ids))
for s in ['fit','eval']:
    print(s,'FSD groups',len(d[s]),'shared IDs',len(ids.intersection(row['id'] for row in d[s])))
