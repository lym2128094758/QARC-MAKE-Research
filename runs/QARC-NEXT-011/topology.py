"""Supplement missing topology fields using source hierarchy edges, without score tuning."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from io11 import BASE, DELTA, SCALE, T, bound, csv_out, e, git, interval, read, rows
from models import graph_oid
from oracle import Dag
from rebuild import l0_outcome


def topology(graph, query):
    if len(query) <= 1:
        return 'singleton'
    if any((a,b) in graph.distance or (b,a) in graph.distance for a,b in combinations(query,2)):
        return 'contains_comparable_pair'
    ancestor = any(all((node,a) in graph.distance for a in query) for node in range(graph.n))
    descendant = any(all((a,node) in graph.distance for a in query) for node in range(graph.n))
    if ancestor and descendant:
        return 'antichain_shared_ancestor_and_descendant'
    if ancestor:
        return 'antichain_shared_ancestor'
    if descendant:
        return 'antichain_shared_descendant'
    return 'antichain_neither'


def run(repo, assets, out):
    pub = e(repo,'010')
    common = Dag(*graph_oid(repo,assets,True))
    co = e(repo,'007B')
    official = read(bound(co/'graph.json',read(co.parent/'protocol.json')['graph_sha256']))
    coco = Dag([r['id'] for r in official['nodes']],[(r['parent'],r['child']) for r in official['edges']])
    manifest = pub/'audio-groups.json'
    blob = git(repo,'show',f'{BASE}:{manifest.relative_to(repo).as_posix()}')
    if sha256(blob).hexdigest()!=read(pub.parent/'audio-freeze.json')['admitted_manifest_sha256']:
        raise ValueError('audio hierarchy differs from frozen manifest')
    audio = read(manifest)
    audio_graph = Dag(audio['mids'],audio['edges'])
    input_fit = read(pub/'m5-fit-summary.json')['raw_sha256']['independent-fit']
    input_audio = read(pub/'audio-score-summary.json')['raw_sha256']['audio-l1']
    blocks = [('L0','old_independent',None,common,bound(pub/'independent-fit.raw.jsonl.gz',input_fit)),
              ('L1','audio','ast',audio_graph,bound(pub/'audio-l1.raw.jsonl.gz',input_audio))]
    for item in read(pub/'l1-run-index.json'):
        _,ds,model = item['file'].removesuffix('.raw.jsonl.gz').split('-')
        blocks.append(('L1',ds,model,common if ds=='common' else coco,bound(pub/item['file'],item['sha256'])))
    cells=defaultdict(Counter)
    bundles=defaultdict(dict)
    labels={}
    for layer,ds,model,graph,source in blocks:
        for row in rows(source):
            unit=row.get('group',row['id'])
            query=tuple(sorted(row.get('q',row.get('query'))))
            if layer=='L0':
                status,d,k=l0_outcome(row,'joint')
                if status!='evaluated':
                    continue
                decisions=[(1,d,k)]
            else:
                solution=row.get('joint',row.get('solution'))
                decisions=[]
                for i,cutoff in enumerate(DELTA):
                    d=all(v is not None and v<=cutoff for v in row['single'])
                    decisions.append((cutoff/SCALE,d,d and solution['decision'][i] in ('over','infeasible')))
            cache_key=ds,query
            if cache_key not in labels:
                labels[cache_key]=topology(graph,query)
            shape=labels[cache_key]
            for delta,d,k in decisions:
                cell=(layer,ds,model or row['model'],delta,shape)
                cells[(*cell,T[row['t']])].update(N=1,D=d,K=k)
                state=bundles[cell].setdefault((unit,query),[False,False])
                state[0]|=d
                state[1]|=k
    for cell,items in bundles.items():
        cells[(*cell,'unique')].update(N=len(items),D=sum(d for d,k in items.values()),K=sum(k for d,k in items.values()))
    totals=defaultdict(Counter)
    detail=[]
    for (layer,ds,model,delta,shape,tau),c in sorted(cells.items()):
        detail.append(dict(layer=layer,dataset=ds,model=model,delta=delta,tau=tau,topology=shape,**c))
        total=totals[layer,ds,model,delta,tau]
        total.update(c)
        total['antichain_K']+=c['K'] if shape.startswith('antichain') or shape=='singleton' else 0
    summary=[]
    for (layer,ds,model,delta,tau),c in sorted(totals.items()):
        summary.append(dict(layer=layer,dataset=ds,model=model,delta=delta,tau=tau,**c,
            antichain_share=c['antichain_K']/c['K'] if c['K'] else None,
            antichain_Wilson95=interval(c['antichain_K'],c['K'])))
    n_l0=sum(r['N'] for r in summary if r['layer']=='L0' and r['tau']!='unique')
    n_l1=sum(r['N'] for r in summary if r['layer']=='L1' and r['tau']!='unique')
    if (n_l0,n_l1)!=(27000,2*63639):
        raise ValueError('incomplete topology replay')
    csv_out(out/'topology-verified.csv',detail)
    csv_out(out/'topology-antichain.csv',summary)
    print(f'Source-edge topology completed for {n_l0} L0 records and {n_l1} L1 threshold evaluations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('repo','assets','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    run(a.repo,a.assets,a.out)
