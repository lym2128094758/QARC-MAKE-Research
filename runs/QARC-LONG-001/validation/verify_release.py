"""Check a clean checkout's release and replay public records without score caches."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from io_long import HERE, digest, read, rows
from plot_long import checks,render


def verify():
    for line in (HERE/'checksums.sha256').read_text(encoding='utf8').splitlines():
        expected,name=line.split('  ',1)
        path=(HERE/name).resolve()
        if not path.is_relative_to(HERE) or digest(path)!=expected:
            raise ValueError(f'delivery digest differs: {name}')
    evidence=HERE/'evidence'
    result=read(evidence/'results.json')
    planned={(c['dataset'],c['model'],c['recipe'],c['track'],c['tau']):c for c in read(HERE/'PLAN.json')['grid']}
    observed={}
    for c in result['cells']:
        k=c['dataset'],c['model'],c['recipe'],c['track'],c['tau']
        if k in observed or k not in planned:
            raise ValueError(f'incorrect result key: {k}')
        observed[k]=c
    if set(planned)!=set(observed):
        raise ValueError('missing planned cells')
    count=Counter()
    unit_cells=defaultdict(set)
    pairs=defaultdict(dict)
    for f in sorted(evidence.glob('cal-*.samples.jsonl.gz')):
        _,ds,model,_ = f.name.removesuffix('.samples.jsonl.gz').split('-',3)
        for r in rows(f):
            k=ds,model,r['r'],r['q'],r['t']
            if r['u'] in unit_cells[k] or not 0<=r['k']<=r['d']<=1:
                raise ValueError(f'invalid record: {k}')
            value,flags=r['o'],r['m']
            if not -1<=value<=4 or (value<0)!=(flags==0):
                raise ValueError(f'invalid optimum bitmap: {k}')
            if flags and (flags>=1<<16 or any(i.bit_count()!=value for i in range(16) if flags&(1<<i))):
                raise ValueError(f'wrong cardinality in optimum bitmap: {k}')
            count[k,'N']+=1
            count[k,'D']+=r['d']
            count[k,'K']+=r['k']
            unit_cells[k].add(r['u'])
            if (ds,model,r['q'])==('OI','siglip','fixed') and r['r'] in ('fivefold','native'):
                pairs[r['t'],r['r']][r['u']]=r['d']+r['k']
    for k,r in observed.items():
        if r['status']=='PASS':
            if any(count[k,v]!=r[v] for v in ('N','D','K')):
                raise ValueError(f'public raw replay disagreement: {k}')
        elif count[k,'N'] or r['K'] is not None:
            raise ValueError(f'NA incorrectly carries measured output: {k}')
    for summary in (r for r in result['paired'] if r['label']=='SigLIP_transition'):
        t=summary['left_key'][-1]
        a,b=pairs[t,'fivefold'],pairs[t,'native']
        counts=Counter((a[k],b[k]) for k in a)
        if a.keys()!=b.keys() or [[counts[i,j] for j in range(3)] for i in range(3)]!=summary['states_3x3']:
            raise ValueError('SigLIP public transition mismatch')
    delivered=sum(count[k,'N'] for k in observed)
    with tempfile.TemporaryDirectory(prefix='qarc-long-plot-') as temp:
        fresh=Path(temp)
        render(result,fresh)
        checks(HERE/'figures',fresh)
    print('Verified public release:',len(observed),'cells,',delivered,'visual/audio calibration rows, eight figure files')


if __name__=='__main__':
    verify()
