"""Resume Table 3 on common known cells and index archived M6 effects."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from audit_common import dump, evidence, gz_rows, read_csv, write_csv

SCALE = 25 * (1 << 40)
DETERMINISTIC = ('exact','lowest','violation')
KNOWN = {'explicit_negative':0,'direct_positive':1}


def displayed(result, query):
    if result['status'] != 'feasible':
        raise ValueError('missing result from accepted M5 cohort')
    kept = sorted(set(query) - set(result['removed']))
    pairs = dict(zip(kept, result['displayed'], strict=True))
    witness = result.get('full_witness_grid')
    if witness is not None and any(value != witness[key] for key,value in pairs.items()):
        raise ValueError('displayed values and full witness disagree')
    return pairs


def classification(values):
    positives = sum(y for y,s in values)
    if not positives or positives == len(values):
        return None, None
    shown_positive = sum(s >= SCALE//2 for y,s in values)
    tp = sum(y for y,s in values if s >= SCALE//2)
    seen = found = 0
    ap = 0
    for score, group in groupby(sorted(values,key=lambda x:x[1],reverse=True),key=lambda x:x[1]):
        group = list(group)
        here = sum(y for y,s in group)
        seen += len(group)
        found += here
        ap += (here/positives)*(found/seen)
    return 2*tp/(positives+shown_positive), ap


def audit_masks():
    for dataset in ('old','coco'):
        for budget in (0,1):
            source = evidence('008') / f'{dataset}-m5-delta{budget}.jsonl.gz'
            for ensemble in ('three_deterministic','including_all_50_random'):
                masks = Counter()
                cells = defaultdict(list)
                covered_images = 0
                images = set()
                for row in gz_rows(source):
                    if row['id'] in images:
                        raise ValueError('duplicate withdrawal image')
                    images.add(row['id'])
                    policies = row['policies']
                    known = {int(v): KNOWN[status] for v,status in row['labels'].items() if status in KNOWN}
                    masks['query_cells'] += len(row['q'])
                    masks['original_known'] += len(known)
                    entries = {name:displayed(policies[name],row['q']) for name in DETERMINISTIC}
                    common = set(known).intersection(*(entries.values()))
                    if ensemble == 'including_all_50_random':
                        if len(policies['random']) != 50:
                            raise ValueError('missing archived repeated random withdrawals')
                        for attempt in policies['random']:
                            common.intersection_update(displayed(attempt,row['q']))
                    covered_images += bool(common)
                    masks['positive'] += sum(known[v] for v in common)
                    masks['negative'] += sum(not known[v] for v in common)
                    for name, scores in entries.items():
                        cells[name].extend((v,known[v],scores[v]) for v in common)
                for policy in DETERMINISTIC:
                    values = cells[policy]
                    f1, ap = classification([(y,s) for _,y,s in values])
                    per_label = defaultdict(list)
                    for v,y,s in values:
                        per_label[v].append((y,s))
                    macro = [score for items in per_label.values() if (score:=classification(items)[1]) is not None]
                    yield dict(dataset=dataset, budget=budget, mask=ensemble, policy=policy, images=len(images),
                               known_before=masks['original_known'], known_common=len(values),
                               common_positive=masks['positive'], common_explicit_negative=masks['negative'],
                               images_with_common_known=covered_images,
                               retained_common_query_coverage=len(values)/masks['query_cells'],
                               micro_f1_at_point_50=f1, micro_ap=ap, macro_AP_eligible_labels=len(macro),
                               macro_ap=sum(macro)/len(macro) if macro else None,
                               estimand='conditional on known, retained in all listed methods and both label signs; no missing-as-negative')


def main(out):
    m5 = list(audit_masks())
    write_csv(out/'table3-common-mask.csv',m5)
    data = dict(
        table3=m5,
        table3_withdrawals=list(read_csv(evidence('008')/'m5-table.csv')),
        table4_coco_jpeg=list(read_csv(evidence('008')/'m6-table.csv')),
        table4_old_pilot=list(read_csv(evidence('004')/'jpeg-cells.csv')),
        table4_noise_blur='not available, no new perturbations generated',
        table4_note='all paired and unpaired archived intervals retain source study status'
    )
    dump(out/'comparison-evidence.json',data)
    print(f'{len(m5)} M5 policy/mask rows. COCO JPEG rows {len(data["table4_coco_jpeg"])}.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
