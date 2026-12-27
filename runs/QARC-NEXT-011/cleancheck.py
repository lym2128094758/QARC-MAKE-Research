"""Check deterministic regenerated outputs across two empty-directory runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from io11 import digest,dump,read


def canonical(data):
    payload=dict(data)
    counters=payload['counters'].copy()
    counters.pop('raw_rows_seconds')
    payload['counters']=counters
    return sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def run(first,second,out):
    stable=[]
    json_a=canonical(read(first/'tables-rebuilt.json'))
    json_b=canonical(read(second/'tables-rebuilt.json'))
    if json_a!=json_b:
        raise ValueError('reconstructed scientific JSON changed')
    for name in ('l0-rebuilt.csv','unique-bundles.csv','candidate-keys-normalized.csv'):
        a,b=(digest(p/name) for p in (first,second))
        if a!=b:
            raise ValueError(f'published table differs across clean runs: {name}')
        stable.append(dict(file=name,sha256=a))
    for file in sorted((second/'figures').iterdir()):
        if not file.name.startswith('figure-'):
            continue
        a,b=digest(first/'figures'/file.name),digest(file)
        if a!=b:
            raise ValueError(f'figure differs across clean runs: {file.name}')
        stable.append(dict(file=file.name,sha256=a))
    if len(stable)!=9:
        raise ValueError('table and figure output inventory incomplete')
    dump(out/'A5-clean-room.json',dict(statistics_canonical_sha256=json_a,stable_outputs=stable,
          ignored_only='wall time in scientific JSON',
          scope='archival per-record statistics and all Figure 3–5 PDF/PNG independently rebuilt twice; score-level and original-media subsets separately checked'))
    print('A5 clean-room byte matches:',len(stable),'; canonical scientific JSON identical',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('first','second','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    run(a.first,a.second,a.out)
