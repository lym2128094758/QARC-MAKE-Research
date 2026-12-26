"""Normalize archived results and enumerate the incremental MAKE v2 gap matrix."""
import argparse
from collections import Counter
from decimal import Decimal
from math import sqrt
from pathlib import Path

from audit_common import TAUS, dump, evidence, load, read_csv, write_csv


def wilson(x, n):
    if not n:
        return None
    z = 1.959963984540054
    p = x/n
    scale = 1 + z*z/n
    center = (p + z*z/(2*n))/scale
    rad = z*sqrt((p*(1-p)+z*z/(4*n))/n)/scale
    return 0.0 if x == 0 else max(0.0, center-rad), 1.0 if x == n else min(1.0, center+rad)


def rate_fields(n, d, k):
    assert 0 <= k <= d <= n
    result = dict(N=n, D=d, K=k)
    for name, num, den in [('D_N', d, n), ('K_N', k, n), ('K_D', k, d)]:
        interval = wilson(num, den)
        result.update({name: num/den if den else None,
                       name+'_lo': interval[0] if interval else None,
                       name+'_hi': interval[1] if interval else None})
    return result


def numeric(row, *keys):
    for key in keys:
        if row.get(key) not in ('', None):
            return int(row[key])
    return None


def design(dataset, model, mapping, family, k, tau, *, semantics='corrected', delta='1'):
    split, taxonomy = {
        'Open Images old': ('official V4 validation, old exploratory', 'OID Subcategory 601'),
        'Open Images frozen': ('official test, frozen NEXT-007', 'OID Subcategory 601'),
        'COCO-Stuff': ('2017 validation, previously inspected', 'publisher 174-node extracted DAG'),
        'FSD50K dev': ('development pilot', 'AudioSet 192-node induced DAG'),
        'second domain': ('unlocked', 'unlocked'),
    }[dataset]
    return dict(dataset=dataset, split=split, hierarchy=taxonomy, model=model, mapping=mapping,
                query_family=family, k=k, epsilon='0.10', tau=tau, delta=delta,
                unit='image-query bundle x budget within cell', semantics=semantics)


def from_history():
    collections = [
        ('003', 'diagnostic.csv', 'Open Images old'),
        ('004', 'calibration-cells.csv', 'Open Images old'),
        ('005', 'affine-cells.csv', 'Open Images old'),
        ('005', 'audio-cells.csv', 'FSD50K dev'),
        ('006', 'image-cells.csv', 'Open Images old'),
        ('007B', 'cells.csv', 'COCO-Stuff'),
    ]
    for run, name, dataset in collections:
        for r in read_csv(evidence(run) / name):
            raw_mapping = r.get('map', r.get('mapping', 'fivefold clean-only standardized'))
            if 'tau' in r:
                value = Decimal(r['tau'])
                tau = f'{value:.2f}' if value.quantize(Decimal('.01')) == value else r['tau']
            else:
                tau = TAUS[int(r['t'])]
            k = r.get('k', '4')
            semantics = r.get('semantics', r.get('view', 'corrected')).replace('revised', 'corrected')
            family = r.get('family', r.get('track', 'own'))
            if family == 'own':
                family = 'top'
            if family == 'threshold':
                k = 'variable <=8'
            mapping = ('fivefold clean-only standardized' if raw_mapping == 'crossfit' else raw_mapping)
            if run == '003' and 'without_thumbnails' in semantics:
                semantics = 'legacy' if semantics.startswith('legacy') else 'corrected'
                dataset_split = 'official V4 validation, old exploratory, thumbnail exclusions'
            else:
                dataset_split = None
            state = 'reusable archival'
            reason = 'historical experiment on previously inspected inputs'
            if run == '005' and dataset == 'Open Images old':
                mapping = f'affine control: {r["lane"]}'
                family = 'fixed_vit'
                if r['lane'] == 'sync':
                    semantics += '; action domain and budgets also affine-transformed'
                reason = 'affine coordinate or action-domain control, separate estimand'
            if dataset == 'FSD50K dev':
                reason = 'development only; independent evaluation remains missing'
            if semantics in ('legacy', 'old_tau_capped'):
                state = 'unusable for corrected endpoint'
                reason = 'historical tau cap, retain for paired semantic audit'
            item = design(dataset, r.get('model', 'AST'), mapping, family, k, tau, semantics=semantics)
            if dataset_split:
                item['split'] = dataset_split
            if run == '004' and r['t'] == '3':
                item['mapping'] += ' (equal D)'
                reason = 'data-dependent tau matched to target D; separate sensitivity'
            elif run in ('004','006') and raw_mapping in ('crossfit','old_crossfit'):
                reason += '; registered with archived 003 results when same model/query/cohort, never pool repeated rows'
            if run == '005' and dataset == 'Open Images old' and r['lane'] == 'sync':
                item['epsilon'] = '0.05 (0.10 reference)'
                item['tau'] = f'{Decimal(tau)/2} ({tau} reference)'
            yield dict(item, table='1', status=state, reason=reason,
                       source=f'runs/QARC-NEXT-{run}/evidence/{name}',
                       **rate_fields(int(r['N']), int(r['D']), int(r['K'])),
                       finite_D=numeric(r, 'finite_D', 'D_finite'), finite_K=numeric(r, 'finite_K', 'K_finite'),
                       joint_infeasible=numeric(r, 'joint_infeasible'),
                       joint_infeasible_in_D=numeric(r, 'joint_infeasible_in_D', 'conditional_joint_infeasible'),
                       unresolved=numeric(r, 'numerical_unresolved', 'numerical_boundary_rows'),
                       empty=numeric(r, 'empty'), unmatched=numeric(r, 'unmatched'))


def formal():
    # This is the only NEXT-007 outcome file read here.
    r = load(evidence('007') / 'prevalence.json')
    summary = r['ratio_summary']
    item = design('Open Images frozen', 'vit', 'independent_standardized', 'top', '4', '0.20')
    return dict(item, table='1', status='frozen published aggregate', source='runs/QARC-NEXT-007/evidence/prevalence.json',
                reason='one approved prevalence endpoint; no extension on frozen queue',
                **rate_fields(summary['N'], summary['D'], summary['K']),
                finite_D=summary['finite_only']['denominator'], finite_K=summary['finite_only']['numerator'],
                joint_infeasible=summary['joint_infeasible'], joint_infeasible_in_D=summary['conditional_joint_infeasible'],
                unresolved=r['unresolved'])


def gaps(history, supervised_n):
    wanted = [('Open Images old', 'fivefold clean-only standardized', model, 3000)
              for model in ('vit', 'rn50', 'siglip')]
    wanted += [('COCO-Stuff', 'standardized', model, 3998) for model in ('vit', 'rn50', 'siglip')]
    wanted += [('Open Images old', 'fivefold supervised logits', 'oidv2_resnet101', supervised_n)]
    existing = {(r['dataset'], r['mapping'], r['model'], r['query_family'], str(r['k']), r['tau']): r
                for r in history if r['semantics'] == 'corrected' and 'thumbnail exclusions' not in r['split']}
    for dataset, mapping, model, n in wanted:
        queries = [('top', k) for k in (1,2,4,8)]
        queries += [('threshold','variable <=8')]
        queries += [(kind, 4) for kind in ('random', 'antichain', 'shared_ancestor', 'shared_descendant')]
        for family, k in queries:
            for tau in TAUS:
                key = dataset, mapping, model, family, str(k), tau
                if key in existing:
                    continue
                reason = 'no like-for-like archival cell; gate required'
                status = 'missing'
                if dataset == 'COCO-Stuff' and family == 'shared_descendant':
                    status = 'unusable by topology'
                    reason = 'no COCO node has four strict ancestors in depth-one extracted DAG'
                if model == 'oidv2_resnet101':
                    reason = 'candidate induced 545-MID graph; train overlap and graph/scope freeze pending'
                item = design(*key)
                yield dict(item, table='1', status=status, reason=reason,
                           estimated_evaluations=n if status == 'missing' and n else None)
    yield dict(design('second domain','unlocked','unlocked','top + controls','1/2/4/8','0.15/0.20/0.30'),
               table='1', status='missing', reason='domain has not passed lock; cell and image counts not identifiable')


def task_inventory(out):
    rows = [
        ('001', 'Phase 0', 'frozen v1 aggregates and dependency preflight', 'historical only', 'missing original row-level frozen inputs', '06_需要原作者提供的材料.md'),
        ('002', 'Phase 0 / Table 1', '3,000 old images, labels, hierarchy, crossfit and two CLIP scores', 'reusable assets', 'not the author frozen 3,000', 'evidence/verification.json'),
        ('003', 'Tables 1/2/3/5', 'crossfit query matrix, SigLIP, baseline, M5 and joint projection intervals', 'reusable exploratory', 'L1 singleton status absent from old archives', 'README.md'),
        ('004', 'Tables 1/4', 'four scoring maps, matched comparisons, JPEG pilot, model/domain probes', 'reusable exploratory', 'JPEG pilot not full Open Images, no noise/blur', 'README.md'),
        ('005', 'Tables 1/4', 'affine and real greedy counterexample, fits/test manifest, AST dev', 'reusable exploratory', '300 sound development outcomes do not close domain gate', 'README.md'),
        ('006', 'Table 1', 'independent 1,000 fit and old 3,000 rehearsal, grouped audio audit', 'reusable separate fit lane', 'the 1,000 are fitting units; no test refitting', 'README.md'),
        ('007', 'Table 1', 'one frozen prevalence statistic and L0 audit', 'frozen published summary', 'no arms or release-time extensions on this cohort', 'evidence/prevalence.json'),
        ('007B', 'Table 1', '3,998 COCO multimodel exploration; induced depth-one publisher hierarchy', 'reusable cross-dataset', 'natural-image domain; control topology differs', 'README.md'),
        ('008', 'Tables 3/4/5', 'paired M5 policies, baseline summaries and COCO JPEG evidence', 'reusable exploratory', 'classification masks, noise/blur and full L1 remain open', 'README.md'),
    ]
    write_csv(out, [dict(task=f'QARC-NEXT-{run}', target=target, results=results, status=status,
                         condition=condition, source=f'runs/QARC-NEXT-{run}/{source}')
                    for run,target,results,status,condition,source in rows])


def other_tables(out):
    base = 'runs/QARC-NEXT-009/evidence/'
    fit = 'fivefold clean-only standardized'
    for tau in TAUS:
        path=out/'table2a-antichain-preflight.json'
        if path.exists():
            rows = [r for r in load(path) if r['tau']==tau]
            yield dict(design('Open Images old','vit',fit,'antichain','4',tau,delta='L1 joint/singleton'),
                       table='2a', status='engineering preflight', N=len(rows),
                       unit='bundle × budget within cell', source=base+path.name,
                       reason='100 real reused images, retain joint and singleton supports separately')
    path = out/'table2b.csv'
    if path.exists():
        for r in read_csv(path):
            unique = r['scope']=='unique any budget'
            item = design(r['dataset'],r['model'],r['mapping'],r['query_family'],'4',
                          '0.15/0.20/0.30' if unique else r['scope'])
            if unique:
                item['unit']='image and sorted query, eligible or positive in any budget'
            yield dict(item,
                       table='2b', status='reusable archival reanalysis', source=base+path.name,
                       **rate_fields(*(int(r[k]) for k in ('N','D','K'))),
                       count_variant=r['scope'], reason='unique bundle or events, never pool across these rows')
    for r in read_csv(evidence('008')/'m5-table.csv'):
        dataset, mapping = ('Open Images old',fit) if r['dataset']=='old' else ('COCO-Stuff','standardized')
        item = design(dataset,'vit',mapping,'top','4','0.20',delta=r['retained_edit_budget'])
        item['unit']='event image; random repeats cluster within image'
        yield dict(item, table='3', status='reusable archival reanalysis', N=int(r['images']),
                   condition=r['strategy'], source='runs/QARC-NEXT-008/evidence/m5-table.csv',
                   reason='withdrawal baselines; see NEXT-009 common mask separately')
    for run,file,dataset in [('004','jpeg-cells.csv','Open Images old'),('008','m6-table.csv','COCO-Stuff')]:
        for r in read_csv(evidence(run)/file):
            item=design(dataset,r.get('model','vit'),fit if dataset=='Open Images old' else 'standardized',
                        r['track'],'4',f'{float(r.get("tau",.2)):.2f}')
            yield dict(item, table='4', status='reusable archival reanalysis', condition='JPEG Q'+r['quality'],
                       source=f'runs/QARC-NEXT-{run}/evidence/{file}',
                       **rate_fields(*(int(r[k]) for k in ('N','D','K'))),
                       reason='separate fixed/condition-own JPEG track; Q0 denotes clean')
    path=out/'table5-l1.csv'
    if path.exists():
        for r in read_csv(path):
            yield dict(design('Open Images old',r['model'],fit,'top','4',r['tau'],delta=r['delta']),
                       table='5', status='reusable archival reanalysis', source=base+path.name,
                       **rate_fields(*(int(r[k]) for k in ('N','D','K'))),
                       reason='L1 denominator independently recomputed, joint certificates reverified')
    for table,condition,reason in [
        ('2a','full anti-4 equality','8,700 more old-image evaluations if same three budgets are locked'),
        ('3','common-mask classification','no usable macro-AP labels; random common mask empty'),
        ('4','noise and blur','await clean controls, perturbation recipes and independent gate'),
        ('5','new L1 cells, topology and latency','await locked L1 axes, edge deletion and subgraph/whole graph experiment'),
        ('Phase 0','old frozen author cohort','original per-image scores and certificates unavailable; reporting assets only'),
        ('Phase 3','release','analysis preview available; clean-room and B5 audit pending'),
    ]:
        yield dict(table=table,condition=condition,status='missing separate work package',
                   reason=reason,source='runs/QARC-NEXT-009/缺口清单.md')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    history = list(from_history())
    missing = list(gaps(history, 3000))
    frozen = formal()
    additional = list(other_tables(args.out))
    write_csv(args.out / 'coverage.csv', history + [frozen] + missing + additional)
    dump(args.out/'formal-published-summary.json',dict(frozen,mapping='independent fit (frozen)',frozen=True))
    task_inventory(args.out / 'task-inventory.csv')
    print('Coverage by status:', dict(Counter(row['status'] for row in history + [formal()] + missing)))
    print('Candidate missing evaluations at existing cohort ceilings:',
          sum(int(r.get('estimated_evaluations') or 0) for r in missing))
    print('Tables 2a to 5 plus separate release work packages:',dict(Counter(r['table'] for r in additional)))


if __name__ == '__main__':
    main()
