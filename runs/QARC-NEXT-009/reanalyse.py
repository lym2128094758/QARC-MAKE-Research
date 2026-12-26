"""Recompute L0 structure and L1 denominators from previously inspected inputs."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

from audit_common import RUNS, TAUS, digest, dump, evidence, gz_rows, load, oi_taxonomy, reachability, smoke_manifest, write_csv
from coverage import rate_fields, wilson

sys.path.insert(0, str(RUNS / 'QARC-NEXT-003'))
from diagnose import EPS, SCALE, TAUS as TAU_GRID, load as load_scores
from verify_saved import certified_projection
from diagnose import Scores


def archived(assets, folder, receipt):
    receipts = load(evidence('003') / receipt)['batches']
    root = assets / 'QARC-NEXT-003' / folder
    for record in receipts:
        path = root / record['file']
        if digest(path) != record['sha256']:
            raise ValueError(f'unverified archive shard: {path}')
        yield from gz_rows(path)


def classification(q, below):
    pairs = list(combinations(q, 2))
    return 'antichain' if not any(b in below[a] or a in below[b] for a, b in pairs) else (
        'chain' if all(b in below[a] or a in below[b] for a, b in pairs) else 'mixed')


def rows_for_topology(assets):
    oids, oi_edges = oi_taxonomy(assets)
    oi_index = {mid: i for i, mid in enumerate(oids)}
    oi = reachability(list(range(len(oids))), [(oi_index[a], oi_index[b]) for a,b in oi_edges])[0]
    for folder, receipt in [('full', 'full-runtime.json'), ('siglip-checks', 'siglip-checks-runtime.json')]:
        for row in archived(assets, folder, receipt):
            if row['status'] != 'evaluated' or row['k'] != 4 or row['family'] not in ('top','fixed_vit'):
                continue
            yield 'Open Images old', row['model'], 'crossfit', row['family'], row, oi, f'003/{folder}'
    for model in ('vit','rn50','siglip'):
        for row in gz_rows(evidence('006') / f'{model}-new-rows.jsonl.gz'):
            if row['cell'].startswith('independent_standardized-own-k4-') and row['status'] == 'evaluated':
                yield 'Open Images old', model, 'independent_standardized', 'top', row, oi, '006/evidence'
    graph = load(evidence('007B') / 'graph.json')
    c_index = {node['id']: i for i, node in enumerate(graph['nodes'])}
    coco = reachability(list(range(len(c_index))), [(c_index[e['parent']], c_index[e['child']]) for e in graph['edges']])[0]
    for model in ('vit','rn50'):
        for row in gz_rows(evidence('007B') / f'{model}-per-image.jsonl.gz'):
            if row['k'] == 4 and row['status'] == 'evaluated':
                yield 'COCO-Stuff', model, row['mapping'], 'top', row, coco, '007B/evidence'


def table2b(assets, out):
    cells = defaultdict(Counter)
    seen = defaultdict(set)
    bundles = defaultdict(dict)
    strata = defaultdict(Counter)
    inverse = {}
    fields = ('dataset','model','mapping','query_family','source')
    for dataset, model, mapping, family, row, below, source in rows_for_topology(assets):
        key = dataset, model, mapping, family, source
        tau = row['t']
        image_key = row['id'], tuple(sorted(row['q']))
        if row['id'] in seen[key,tau]:
            raise ValueError(f'duplicate image in {key} {tau}')
        seen[key,tau].add(row['id'])
        structure = classification(row['q'], below)
        graph_id = dataset
        if graph_id not in inverse:
            ancestors = {v: set() for v in below}
            for a, descendants in below.items():
                for b in descendants:
                    ancestors[b].add(a)
            inverse[graph_id] = ancestors
        query = set(row['q'])
        pairs = list(combinations(query, 2))
        shared_ancestor = any((inverse[graph_id][a] & inverse[graph_id][b]) - query for a,b in pairs)
        shared_descendant = any((below[a] & below[b]) - query for a,b in pairs)
        stratum = structure, shared_ancestor, shared_descendant
        if 'antichain' in row and row['antichain'] != (structure == 'antichain'):
            raise ValueError(f'archived antichain disagrees with graph on {key} {image_key}')
        d = all(v is not None and v <= 1 for v in row['single'])
        k = d and (row['l0'] is None or row['l0'] > 1)
        counter = cells[key,tau]
        counter['N'] += 1
        counter['D'] += d
        counter['K'] += k
        counter['joint_infeasible'] += row['l0'] is None
        counter['joint_infeasible_in_D'] += bool(d and row['l0'] is None)
        counter['unresolved'] += bool(row.get('boundary') or row.get('numerical_unresolved'))
        counter['K_'+structure] += k
        subgroup = strata[key,tau,stratum]
        subgroup['N'] += 1
        subgroup['D'] += d
        subgroup['K'] += k
        book = bundles[key]
        old = book.get(image_key, (stratum, False, False))
        if old[0] != stratum:
            raise ValueError('topology changed across budgets')
        book[image_key] = stratum, d or old[1], k or old[2]

    def emit(key, scope, counter, total):
        n, d, k = (counter[a] for a in ('N','D','K'))
        anti = counter['K_antichain']
        return dict(zip(fields,key), scope=scope, **rate_fields(n,d,k),
                    **{a:counter[a] for a in ('K_antichain','K_chain','K_mixed')},
                    anti_share=anti/k if k else None, anti_share_Wilson95=wilson(anti,k),
                    **({a:counter[a] for a in ('joint_infeasible','joint_infeasible_in_D','unresolved')}
                       if scope != 'unique any budget' else {}),
                    bundle_budget_evaluations=total)

    rows = [emit(key, TAUS[tau], counter, counter['N'])
            for (key,tau),counter in sorted(cells.items())]
    for key, book in sorted(bundles.items()):
        counter = Counter(N=len(book))
        for stratum, d, k in book.values():
            counter['D'] += d
            counter['K'] += k
            counter['K_'+stratum[0]] += k
            subgroup = strata[key,3,stratum]
            subgroup['N'] += 1
            subgroup['D'] += d
            subgroup['K'] += k
        total = sum(cells[key,t]['N'] for t in range(3))
        rows.append(emit(key, 'unique any budget', counter, total))
    write_csv(out/'table2b.csv', rows)
    write_csv(out/'table2b-topology.csv', [
        dict(zip(fields,key),scope=TAUS[t] if t<3 else 'unique any budget', structure=s[0],
             shared_strict_ancestor_outside_query=s[1], shared_strict_descendant_outside_query=s[2],
             **rate_fields(c['N'],c['D'],c['K'])) for (key,t,s),c in sorted(strata.items())
    ])
    dump(out/'table2b.json',[dict(row) for row in rows])
    return dict(rows=len(rows), evaluated_bundle_budgets=sum(c['N'] for c in cells.values()),
                total_events_across_strata=sum(c['K'] for c in cells.values()),
                count_unit_warning='strata reuse images; totals are processing volumes, no pooled inference')


class EdgeBoxes:
    """Independent propagation on original direct edges, with all nodes retained."""

    def __init__(self, nodes, edges):
        self.edges = edges
        below, _ = reachability(list(range(nodes)), edges)
        ordered = sorted(range(nodes), key=lambda v: len(below[v]), reverse=True)
        level = [0]*nodes
        child = defaultdict(list)
        for a,b in edges:
            child[a].append(b)
        for a in ordered:
            for b in child[a]:
                level[b] = max(level[b], 1+level[a])
        batches = defaultdict(list)
        for a,b in edges:
            batches[level[a]].append((a,b))
        self.layers = [np.array(batches[key], dtype=np.int64).T for key in sorted(batches)]

    def bounds(self, score, q, tau):
        lo, hi = np.maximum(0, score-tau), np.minimum(SCALE, score+tau)
        lo[list(q)], hi[list(q)] = 0, SCALE
        return lo, hi

    def run(self, score, q, tau):
        lo, hi = self.bounds(score, q, tau)
        for a,b in reversed(self.layers):
            np.maximum.at(lo,a,lo[b]-EPS)
        if np.any(lo > hi):
            return None
        for a,b in self.layers:
            np.minimum.at(hi,b,hi[a]+EPS)
        return lo, hi

    def coordinate_costs(self, score, q, tau):
        bounds = self.run(score, q, tau)
        if bounds is None:
            return None
        lo,hi = bounds
        ix = list(q)
        return np.maximum(0, np.maximum(lo[ix]-score[ix], score[ix]-hi[ix])).tolist()

    def isolated_cost(self, score, q, tau):
        values = self.coordinate_costs(score,q,tau)
        return None if values is None else sum(values)

    def lp(self, score, q, tau):
        from scipy.sparse import coo_matrix
        from scipy.optimize import linprog

        n, k = len(score), len(q)
        lo, hi = self.bounds(score, q, tau)
        row, col, val, rhs = [], [], [], []
        constraints = [((a,-1),(b,1),EPS/SCALE) for a,b in self.edges]
        for j, v in enumerate(q):
            constraints += [((v, 1),(n+j, -1),score[v]/SCALE),
                            ((v,-1),(n+j, -1),-score[v]/SCALE)]
        for i, ((a,a_v),(b,b_v),r) in enumerate(constraints):
            row.extend((i,i))
            col.extend((a,b))
            val.extend((a_v,b_v))
            rhs.append(r)
        matrix = coo_matrix((val,(row,col)),shape=(len(rhs),n+k)).tocsc()
        lower = np.r_[lo/SCALE, np.zeros(k)]
        upper = np.r_[hi/SCALE, np.ones(k)]
        result = linprog(np.r_[np.zeros(n),np.ones(k)], A_ub=matrix, b_ub=rhs,
                         bounds=list(zip(lower,upper)), method='highs-ds', options={'time_limit':2})
        if result.status not in (0,2):
            raise RuntimeError(f'full LP unresolved: {result.message}')
        if result.status == 2:
            return None, None
        residual = max(0, float(np.max(matrix@result.x-rhs)),
                       float(np.max(lower-result.x)), float(np.max(result.x-upper)))
        return float(result.fun), residual


def table2a(assets, out, ids, data, boxes):
    selection = {key for key, _, _ in smoke_manifest(assets)}
    rows = []
    for r in archived(assets, 'full', 'full-runtime.json'):
        if r['id'] not in selection or r['model'] != 'vit' or r['family'] != 'antichain':
            continue
        if not r.get('antichain') or r['status'] != 'evaluated' or ids[r['i']] != r['id']:
            raise ValueError('invalid archived antichain input')
        q, tau, score = r['q'], TAU_GRID[r['t']], data['vit'][r['i']]
        t0 = perf_counter()
        costs = boxes.coordinate_costs(score,q,tau)
        clip = sum(costs) if costs is not None else None
        fast_time = perf_counter()-t0
        t0 = perf_counter()
        lp, residual = boxes.lp(score,q,tau)
        lp_time = perf_counter()-t0
        singleton = [boxes.lp(score,[v],tau)[0] for v in q]
        exact_single = [boxes.isolated_cost(score,[v],tau) for v in q]
        diff = abs(clip/SCALE-lp) if clip is not None and lp is not None else None
        coord_diff = (max(abs(a/SCALE-b) for a,b in zip(costs,singleton,strict=True))
                      if costs is not None and all(x is not None for x in singleton) else None)
        two_positive = sum(x > 0 for x in costs) >= 2 if costs is not None else None
        over_largest = lp > max(singleton) + 1e-8 if lp is not None and all(x is not None for x in singleton) else None
        passed = (clip is None and lp is None) or (diff is not None and diff <= 1e-8 and residual <= 1e-8)
        singles_match = all((a is None and b is None) or
                            (a is not None and b is not None and abs(a/SCALE-b)<=1e-8)
                            for a,b in zip(exact_single,singleton,strict=True))
        passed = passed and singles_match
        if over_largest is not None:
            passed = passed and coord_diff is not None and coord_diff <= 1e-8 and two_positive == over_largest
        rows.append(dict(id=r['id'], tau=TAUS[r['t']], query=r['q'], separable_exact=clip, scale=SCALE,
                         full_lp=lp, residual=residual, difference=diff, pass_check=passed, singleton_lp=singleton,
                         coordinate_costs=costs, max_singleton_diff=coord_diff, exact_singleton=exact_single,
                         two_positive=two_positive, joint_over_largest_singleton=over_largest,
                         interval_seconds=fast_time, full_lp_seconds=lp_time))
    dump(out/'table2a-antichain-preflight.json', rows)
    if len(rows)!=300 or not all(row['pass_check'] for row in rows):
        raise ValueError('antichain preflight failed')
    return dict(images=len(selection), cases=len(rows), feasible=sum(r['full_lp'] is not None for r in rows),
                failed=sum(not r['pass_check'] for r in rows),
                joint_finite_singleton_infeasible=sum(r['full_lp'] is not None and None in r['singleton_lp'] for r in rows),
                structure_eligible=sum(r['joint_over_largest_singleton'] is not None for r in rows),
                structural_positive=sum(r['joint_over_largest_singleton'] is True for r in rows),
                max_singleton_difference=max((r['max_singleton_diff'] or 0) for r in rows),
                max_difference=max((r['difference'] or 0) for r in rows),
                max_primal_residual=max((r['residual'] or 0) for r in rows))


def table5(assets, out, graph, ids, data, boxes):
    counts = defaultdict(Counter)
    max_gap = defaultdict(int)
    min_lower = {}
    max_residual = defaultdict(int)
    failures = []
    for r in archived(assets,'repair-full','repair-full-runtime.json'):
        if ids[r['i']] != r['id'] or len(r['q']) != 4:
            raise ValueError('projection archive keys changed')
        model, t, q = r['model'], r['t'], r['q']
        tau = TAU_GRID[t]
        score = data[model][r['i']]
        joint = r['projection']
        try:
            certified_projection(Scores(graph,score), q,tau,joint)
        except (ValueError, KeyError, ArithmeticError) as error:
            failures.append(dict(id=r['id'],model=model,t=t,error=str(error)))
            continue
        single = [boxes.isolated_cost(score,(v,),tau) for v in q]
        for j, delta in enumerate((TAU_GRID[0],TAU_GRID[2])):
            key = model,t,j
            c = counts[key]
            c['N'] += 1
            d = all(v is not None and v <= delta for v in single)
            c['D'] += d
            c['singleton_infeasible_cases'] += any(v is None for v in single)
            decision = joint['decision'][j]
            c[decision] += 1
            c['infeasible_in_D'] += d and decision == 'infeasible'
            c['finite_strict_over_in_D'] += d and decision == 'over'
            c['unresolved_in_D'] += d and decision == 'uncertain'
            c['K'] += d and decision in ('over','infeasible')
            if 'lower' in joint:
                c['certificate_interval'] += 1
                lb, ub = joint['lower'],joint['upper']
                max_gap[key] = max(max_gap[key],ub-lb)
                min_lower[key] = min(min_lower.get(key,lb),lb)
                # Saved certificates correct any raw stationarity residual with box endpoints.
                res = dict.fromkeys(q,0)
                abs_res = dict.fromkeys(q,1)
                for op,*nodes,mu in joint['dual']:
                    if op == 'path':
                        a,b = nodes
                        res[a] -= mu
                        res[b] += mu
                    else:
                        v, = nodes
                        res[v] += mu if op == 'plus' else -mu
                        abs_res[v] -= mu
                max_residual[key] = max(max_residual[key], *(abs(v) for v in (*res.values(),*abs_res.values())))
    dump(out/'table5-certificate-failures.json', failures)
    if failures:
        raise ValueError('archived projection certificates failed re-verification')
    rows = []
    for (model,t,j), c in sorted(counts.items()):
        key=model,t,j
        rows.append(dict(model=model, mapping='fivefold clean-only standardized', tau=TAUS[t], delta=(.15,.30)[j],
                         **rate_fields(c['N'],c['D'],c['K']),
                         **{col:c[col] for col in ('singleton_infeasible_cases','certificate_interval','within','over','infeasible',
                                                  'uncertain','finite_strict_over_in_D','infeasible_in_D','unresolved_in_D')},
                         min_certified_lower=min_lower[key]/SCALE, max_dual_gap=max_gap[key]/SCALE,
                         max_raw_stationarity_residual=max_residual[key],
                         endpoint_correction='signed residual evaluated on its interval endpoint',
                         coverage='certificate_interval / feasible statuses; infeasible verified separately'))
    write_csv(out/'table5-l1.csv',rows)
    return dict(cases=sum(c['N'] for c in counts.values())//2, threshold_evaluations=sum(c['N'] for c in counts.values()),
                independently_reverified_joint_intervals=sum(c['certificate_interval'] for c in counts.values())//2,
                singleton_denominator_method='raw-edge propagation with one released anchor per solve, no L0 substitution')


def main(assets, out):
    started=perf_counter()
    totals=dict(table2b=table2b(assets,out))
    print(totals,flush=True)
    graph,ids,data,_,_=load_scores(assets/'public-rebuild-v1')
    edgeboxes=EdgeBoxes(len(graph.mids),list(zip(graph.ep.tolist(),graph.ec.tolist())))
    totals['table2a']=table2a(assets,out,ids,data,edgeboxes)
    print(totals['table2a'],flush=True)
    totals['table5']=table5(assets,out,graph,ids,data,edgeboxes)
    totals['wall_seconds']=perf_counter()-started
    dump(out/'archived-reanalysis.json',totals)
    print(totals,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    main(args.assets,args.out)
