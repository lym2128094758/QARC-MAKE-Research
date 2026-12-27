"""Audit M5 coverage under subsets of the recorded 50 random withdrawal draws."""
import argparse
from collections import Counter, defaultdict
from csv import DictWriter
import gzip
from hashlib import file_digest, sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STRATEGIES = ('exact','lowest','violation')
TYPES = {'direct_positive':1,'explicit_negative':0,'unknown':-1,'ancestor_implied':-1,'unannotated':-1}
FULL = 15


def json_rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        yield from map(json.loads, stream)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def intersection(values):
    mask = FULL
    for value in values:
        mask &= value
    return mask


def kept(policy, query):
    if not policy or policy['status'] != 'feasible':
        return 0
    removed = policy['removed']
    if len(set(removed)) != len(removed) or not set(removed) <= set(query):
        raise ValueError('archived withdrawal is not a unique subset of its query')
    if len(policy['displayed']) != len(query)-len(removed):
        raise ValueError('archived display dimensions are inconsistent')
    return sum(1 << j for j,label in enumerate(query) if label not in removed)


def read_contract(record, dataset, delta):
    query = sorted(record.get('query', record.get('q')))
    if len(query) != 4 or query != sorted(set(query)):
        raise ValueError('expected four distinct query indices')
    archived_labels = [record['labels'].get(str(a),-1) for a in query]
    labels = [TYPES.get(label,label) for label in archived_labels]
    if any(label not in (-1,0,1) for label in labels):
        raise ValueError('unknown ternary annotation code')
    policies = record.get('results',record.get('policies'))
    random = policies['random']
    if len(random)!=50:
        raise ValueError('expected 50 archived runs')
    key = sha256(f'QARC-LONG-001:{dataset}:{record["id"]}'.encode()).hexdigest()[:20]
    return dict(dataset=dataset, model=record.get('model','vit'), delta=record.get('delta',delta), u=key,
                q=query, labels=labels, deterministic={method:kept(policies[method],query) for method in STRATEGIES},
                random_masks=[kept(result, query) for result in random],
                feasible_random=sum(result is not None and result['status']=='feasible' for result in random),
                feasible_deterministic=sum(policies[method] is not None and policies[method]['status']=='feasible'
                                           for method in STRATEGIES))


def signed_support(mask, draw_masks):
    """Count draws retaining each nonempty subset of candidate labels."""
    return {sub:sum(draw&sub==sub for draw in draw_masks)
            for sub in range(1,16) if mask&sub==sub}


def curve(det, known, random, test_at):
    supports = signed_support(det,random)
    cells = [s for s in supports if s.bit_count()==1]
    output = []
    prefix = det
    for k in range(51):
        if k:
            prefix &= random[k-1]
        all_subsets = comb(50,k)
        ways = {s:comb(n,k) for s,n in supports.items()}
        cell_count = sum(ways[s] for s in cells)
        known_count = sum(ways[s] for s in cells if known&s)
        # Inclusion-exclusion evaluates the union of the label-survival events.
        bundle_count = sum((1 if s.bit_count()%2 else -1)*v for s,v in ways.items())
        known_bundle = sum((1 if s.bit_count()%2 else -1)*v for s,v in ways.items() if known&s==s)
        actual = (cell_count,known_count,bundle_count,known_bundle)
        if k in test_at:
            brute = [0,0,0,0]
            for draws in combinations(random,k):
                kept_mask = det & intersection(draws)
                pair = kept_mask & known
                brute[0] += kept_mask.bit_count()
                brute[1] += pair.bit_count()
                brute[2] += bool(kept_mask)
                brute[3] += bool(pair)
            if tuple(brute)!=actual:
                raise ValueError(f'finite-library inclusion-exclusion disagreement at k={k}')
        if not (0 <= known_bundle <= bundle_count <= all_subsets
                and 0 <= known_count <= cell_count <= all_subsets*det.bit_count()):
            raise ValueError(f'finite-library totals outside bounds at k={k}')
        output.append((*actual,prefix.bit_count(),(prefix&known).bit_count(),int(bool(prefix)),int(bool(prefix&known))))
    return output


def group_key(row):
    return row['dataset'],row['model'],row['delta']


def source_data(plan):
    references = {}
    records = {}
    for name,expected in plan['archive_sha256'].items():
        path = REPO/name
        if digest(path)!=expected:
            raise ValueError(f'archive digest mismatch: {name}')
        if path.name=='m5.samples.jsonl.gz':
            for r in json_rows(path):
                key = (*group_key(r),r['u'],r['mask'])
                if key in references:
                    raise ValueError('duplicate LONG-001 reference key')
                references[key] = r
            continue
        if path.name=='m5-common.raw.jsonl.gz':
            dataset, fixed = 'common',None
        else:
            dataset,_,contract = path.name.split('.')[0].split('-')
            fixed = int(contract.removeprefix('delta'))
        for r in json_rows(path):
            row = read_contract(r,dataset,fixed)
            key=(*group_key(row),row['u'])
            if key in records:
                raise ValueError('duplicate source image-contract')
            records[key]=row
    return records,references


def audit(plan):
    records, references = source_data(plan)
    sizes = Counter()
    parties = defaultdict(Counter)
    totals = defaultdict(lambda:[0]*8)
    output = []
    for key,row in sorted(records.items()):
        group=key[:-1]
        sizes[group]+=1
        det = intersection(row['deterministic'].values())
        random = row['random_masks']
        support_always = intersection(random)
        known = sum(1<<i for i,y in enumerate(row['labels']) if y!=-1)
        chosen = dict(row['deterministic'], det=det, random_all=support_always, full=det&support_always)
        for method,mask in chosen.items():
            stored = references.pop((*key,method))['cells']
            result = [[label,int(bool(mask&(1<<i))),row['labels'][i]] for i,label in enumerate(row['q'])]
            if stored!=result:
                raise ValueError(f'LONG-001 per-label lookup disagrees: {key} {method}')
        repeats=references.pop((*key,'random_repeats'))['results']
        if [x['known'] for x in repeats]!=[(mask&det&known).bit_count() for mask in random]:
            raise ValueError(f'LONG-001 per-draw known labels differ: {key}')
        support = [sum(bool(mask&(1<<i)) for mask in random) for i in range(4) if det&(1<<i)]
        reason = parties[group]
        reason.update(contracts=1,empty_det=not det,empty_full=not det&support_always,
                      feasible_random=row['feasible_random'],feasible_deterministic=row['feasible_deterministic'],
                      empty_random_draws=sum(not m for m in random),
                      image_has_empty_random_draw=any(not m for m in random),
                      image_random_eliminates_det=bool(det and not det&support_always),
                      det_labels=det.bit_count(), known_det_labels=(det&known).bit_count(),
                      det_labels_never_seen_random=sum(n==0 for n in support),
                      det_labels_sometimes_random=sum(0<n<50 for n in support),
                      det_labels_always_random=sum(n==50 for n in support))
        if support:
            reason['largest_random_retention_of_det_label'] = max(reason['largest_random_retention_of_det_label'],max(support))
        steps = curve(det,known,random,plan['exhaustive_check_draw_counts'])
        for i,values in enumerate(steps):
            for column,v in enumerate(values):
                totals[group,i][column]+=v
        output.append(dict(row,det=det,known=known,full=det&support_always,
                           retained_in_random_draws=[sum(bool(mask&(1<<i)) for mask in random) for i in range(4)]))
    if references or len(records)!=plan['expected_contract_rows']:
        raise ValueError('archive and LONG-001 do not have one-to-one units')
    columns=('cells','known_cells','nonempty_contracts','known_nonempty_contracts')
    grouped=[]
    for (group,k),v in sorted(totals.items()):
        ds,model,delta=group
        den=comb(50,k)
        grouped.append(dict(dataset=ds,model=model,delta=delta,draws=k,allocated=sizes[group],
                       ways=den,**{f'{c}_numerator':v[i] for i,c in enumerate(columns)},
                       **{f'expected_{c}':v[i]/den for i,c in enumerate(columns)},
                       **{f'prefix_{c}':v[i+4] for i,c in enumerate(columns)}))
    all_counts=Counter()
    recheck=[]
    for group,c in sorted(parties.items()):
        ds,model,delta=group
        recheck.append(dict(dataset=ds,model=model,delta=delta,**c))
        peak=c['largest_random_retention_of_det_label']
        all_counts.update({k:v for k,v in c.items() if k!='largest_random_retention_of_det_label'})
        all_counts['largest_random_retention_of_det_label']=max(all_counts['largest_random_retention_of_det_label'],peak)
    return output,grouped,dict(totals=dict(all_counts),contracts=recheck,
              independent_label_mask_crosschecks=len(output)*6,
              independent_random_draw_known_crosschecks=len(output)*50,
              brute_per_contract_draw_counts=plan['exhaustive_check_draw_counts'])


def run(out):
    plan = json.loads((HERE/'PLAN.json').read_bytes())
    output, curve_rows, diagnostics = audit(plan)
    out.mkdir(parents=True,exist_ok=True)
    work = out/'per-contract.jsonl.gz.part'
    with work.open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as packed:
        for r in output:
            packed.write((json.dumps(r,separators=(',',':'),sort_keys=True)+'\n').encode())
    work.replace(out/'per-contract.jsonl.gz')
    with (out/'survival.csv').open('w',encoding='utf8',newline='') as file:
        csv = DictWriter(file,fieldnames=curve_rows[0],lineterminator='\n')
        csv.writeheader()
        csv.writerows(curve_rows)
    data = out/'decomposition.json'
    data.write_bytes((json.dumps(diagnostics,indent=2,ensure_ascii=False)+'\n').encode())
    print(json.dumps(diagnostics['totals'],sort_keys=True))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'evidence')
    run(p.parse_args().out)
