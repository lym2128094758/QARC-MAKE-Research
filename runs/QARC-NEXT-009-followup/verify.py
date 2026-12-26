"""Check delivery receipts and frozen Git paths."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parent/'QARC-NEXT-009'))
from audit_common import REPO,digest,load,read_csv


def run(assets,out):
    v=load(out/'vision-common-axis.json')
    l=load(out/'vision-oracle-cases.json')
    first=load(out/'supervised-logits-receipt.json')
    seen={(r['id'],r['model'],r['tau_index']) for r in l}
    if len(seen)!=len(l) or len(l)!=v['l0_oracle_cases'] or v['failures']:
        raise ValueError('incomplete or duplicate solver verification rows')
    if not all(r['pass_l0'] and (not r['lp_checked'] or r['lp_pass']) for r in l):
        raise ValueError('failed oracle row')
    if sum(r['lp_checked'] for r in l)!=v['l1_full_graph_cases']:
        raise ValueError('LP count differs from case receipt')
    keys=Counter((r['id'],r['tau_index']) for r in l)
    if not all(n==3 for n in keys.values()) or len(keys)!=300:
        raise ValueError('comparison axes do not match across models')
    if v['topology']['shared_pairs_reachable_on_full_axis']-v['topology']['shared_pairs_reachable_on_reduced_axis']!=7:
        raise ValueError('graph reachability audit changed')
    if digest(assets/RUN.name/'supervised-100-logits.npz')!=first['logits_sha256']:
        raise ValueError('supervised logits cache changed')
    a=load(out/'audio-admission.json')
    if a['ready_for_formal'] or a['raw_eval_audio_bytes']!=0:
        raise ValueError('audio metadata boundary failed')
    if dict(Counter(r['disposition'] for r in read_csv(out/'audio-edge-review.csv')))!=a['edge_review_counts']:
        raise ValueError('audio edge dispositions do not match report')
    reserve=assets/RUN.name/'fsd-metadata-reserve.json'
    if digest(reserve)!=a['local_reserve_manifest_sha256'] or len(set(load(reserve)['reserve_ids']))!=a['maximum_one_per_uploader']:
        raise ValueError('audio metadata reservation changed')
    p=load(out/'padchest-preflight.json')
    if len(list(read_csv(out/'padchest-edge-preflight.csv')))!=p['candidate_graph']['edges'] or p['ready_for_formal']:
        raise ValueError('PadChest receipt mismatch')
    subprocess.run(['git','diff','--exit-code','4156032','--','runs/QARC-NEXT-007','paper'],cwd=REPO,check=True)
    print(f'PASS: {len(l)} visual solver cases, {sum(a["edge_review_counts"].values())} audio edges,'
          f' {p["candidate_graph"]["edges"]} clinical edges; frozen files verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('assets','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    run(args.assets,args.out)
