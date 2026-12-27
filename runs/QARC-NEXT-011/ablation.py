"""Rebuild the edge-drop table and independently solve a seeded subset."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from io11 import TAU, T, bound, dump, e, interval, read, rows, seeded
from models import common_scores
from oracle import Dag


def run(repo, assets, out):
    started = perf_counter()
    pub = e(repo, '010')
    reference = read(pub/'ablation-summary.json')
    ids, axis, links, models, _, _ = common_scores(repo, assets)
    scores = models['vit']['grid']
    order = {name: i for i, name in enumerate(ids)}
    ranked = sorted(links, key=lambda p: sha256(f"{reference['seed']}:{p[0]}:{p[1]}".encode()).digest())
    drops = (0, .1, .2)
    removed = {d: set(ranked[:int(len(links)*d)]) for d in drops}
    if [list(p) for p in ranked[:len(removed[.2])]] != reference['removed_ranked_edges']:
        raise ValueError('fixed nested edge ranking differs')
    graphs = {d: Dag(axis, set(links)-removed[d]) for d in drops}
    sample = set(sorted(ids, key=lambda i: seeded('edge-ablation', i))[:100])
    stats = defaultdict(Counter)
    outcomes = {}
    verified = 0
    for r in rows(bound(pub/'ablation.raw.jsonl.gz', reference['raw_sha256'])):
        key, t, drop = r['id'], r['t'], r['drop']
        s = scores[order[key]]
        q = tuple(r['q'])
        joint, single = r['l0'], r['single']
        if (key, t, drop) in outcomes or q != tuple(np.argsort(-s, kind='stable')[:4]):
            raise ValueError(f'ablation row key or locked query differs: {key}, {t}, {drop}')
        d = all(v in (0, 1) for v in single)
        k = d and (joint is None or joint > 1)
        outcomes[key, t, drop] = d, k
        stats[t, drop].update(N=1, D=d, K=k, joint_infeasible=joint is None,
            singleton_infeasible=None in single, joint_feasible_singleton_infeasible=joint is not None and None in single)
        if key in sample:
            dag = graphs[drop]
            value, sets = dag.enum(s, q, TAU[t])
            singles = [dag.enum(s, [node], TAU[t])[0] for node in q]
            if value != joint or singles != single or (sets and tuple(r['edits']) not in sets):
                raise ValueError(f'independent ablation solve differs: {key}, {t}, {drop}')
            verified += 1
    if len(outcomes) != len(ids)*len(T)*len(drops) or verified != 900:
        raise ValueError('wrong ablation row count')
    rng = np.random.default_rng(20261227)
    checked = []
    for old in reference['rows']:
        t, drop = T.index(old['tau']), old['drop']
        c = stats[t, drop]
        if any(old[key] != value for key, value in c.items()) or old['edges'] != len(graphs[drop].edges):
            raise ValueError(f'ablation statistics differ: {t}, {drop}')
        for metric, num, den in [('D_N','D','N'),('K_N','K','N'),('K_D','K','D')]:
            actual = (c[num]/c[den], *interval(c[num],c[den]))
            expected = (old[metric],old[metric+'_lo'],old[metric+'_hi'])
            if not np.allclose(actual,expected,atol=1e-12,rtol=0):
                raise ValueError(f'ablation Wilson replay differs: {t}, {drop}, {metric}')
        result = {**c, 'tau':old['tau'], 'drop':drop, 'edges':len(graphs[drop].edges)}
        if drop:
            diff = []
            for key in ids:
                prior, earlier = outcomes[key,t,0]
                after, later = outcomes[key,t,drop]
                if prior and after:
                    diff.append(int(later)-int(earlier))
            arr = np.asarray(diff)
            boot = [arr[rng.integers(0,len(arr),len(arr))].mean() for _ in range(2000)]
            ci = np.quantile(boot,[.025,.975]).tolist()
            if (len(diff) != old['common_D'] or abs(arr.mean()-old['paired_delta']) > 1e-12
                or not np.allclose(ci,old['ci'],atol=1e-12,rtol=0)):
                raise ValueError(f'ablation paired estimate differs: {t}, {drop}')
            result.update(common_D=len(diff),paired_delta=float(arr.mean()),ci=ci)
        checked.append(result)
    dump(out/'ablation-replay.json', dict(raw_rows=len(outcomes), independent_bundle_checks=verified,
         independent_image_sample=sorted(sample), fixed_edge_seed=reference['seed'], paired_seed=20261227,
         rows=checked, wall_seconds=perf_counter()-started))
    print(f'{len(outcomes)} archived ablation rows, {len(checked)} cells, {verified} independent bundle checks')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('repo','assets','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    run(a.repo,a.assets,a.out)
