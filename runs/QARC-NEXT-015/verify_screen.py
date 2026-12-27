"""Independently reconstruct the blinded coverage gate from public output."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def present(values,q):
    if values is None:
        return set()
    found=set(values)
    if sorted(found)!=values or not found<=q:
        raise ValueError('retention record must be a sorted unique query subset')
    return found


def verify(folder):
    result=load(folder/'result.json')
    plan=load(HERE/'PLAN.json')
    archive=folder/'screen.jsonl.gz'
    if sha(archive)!=result['screen_sha256'] or sha(HERE/'PLAN.json')!=result['config_sha256']:
        raise ValueError('frozen data or record hash differs')
    identifiers=defaultdict(set)
    counters=defaultdict(Counter)
    contracts=defaultdict(Counter)
    hidden=defaultdict(set)
    with gzip.open(archive,'rt',encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            m,u=r['model'],r['u']
            if u in identifiers[m]:
                raise ValueError('repeat unit within a model')
            identifiers[m].add(u)
            eligible=all(x in (0,1) for x in r['single'])
            event=eligible and (r['l0'] is None or r['l0']>1)
            if (eligible,event)!=(r['eligible'],r['hidden']):
                raise ValueError('inconsistent archived eligibility or event')
            if sorted(x['delta'] for x in r['withdrawal'])!=(plan['delta'] if event else []):
                raise ValueError('incomplete contracts for an event, or contracts outside eligible events')
            if event:
                hidden[m].add(u)
            counters[m].update(N=1,D=eligible,K=event)
            q=set(r['q'])
            if len(q)!=4:
                raise ValueError('query dimension differs')
            for row in r['withdrawal']:
                methods=row['deterministic']
                if set(methods)!={'exact','lowest','violation'} or len(row['random'])!=50:
                    raise ValueError('incomplete policy actions')
                deterministic=set.intersection(*(present(v,q) for v in methods.values()))
                full=deterministic.intersection(*(present(v,q) for v in row['random']))
                if (sorted(deterministic),sorted(full))!=(row['deterministic_common'],row['full_common']):
                    raise ValueError('independently reconstructed common masks differ')
                contracts[m,row['delta']].update(contracts=1,det_cells=len(deterministic),det_nonempty=bool(deterministic),
                    full_cells=len(full),full_nonempty=bool(full),random_feasible=sum(v is not None for v in row['random']),
                    random_empty_output=sum(v==[] for v in row['random']),
                    det_output_infeasible=any(v is None for v in methods.values()))
    n=len(next(iter(identifiers.values())))
    if any(ids!=next(iter(identifiers.values())) for ids in identifiers.values()) or n!=plan['screened']:
        raise ValueError('model cohort equivalence or dimension differs')
    if sum(c['N'] for c in counters.values())!=result['screen_record_count']:
        raise ValueError('screened unit count differs')
    for model in result['models']:
        m=model['model']
        if any(model[key]!=value for key,value in counters[m].items()):
            raise ValueError('published L0 counts differ')
        for r in model['contracts']:
            if any(r[key]!=value for key,value in contracts[m,r['delta']].items()):
                raise ValueError('published retention counts differ')
    candidates=load(folder/'blind-candidates.json')
    if (len(candidates['candidates'])!=sum(c['full_cells'] for c in contracts.values())
        or len(candidates['candidates'])!=result['candidate_label_cells']
        or candidates['existing_annotation_examined']):
        raise ValueError('blinded labeling candidates and coverage counts differ')
    return dict(unique_screened_images=n,model_lanes=len(identifiers),
                distinct_hidden_images=len(set.union(*hidden.values())),
                hidden_in_both_models=len(set.intersection(*hidden.values())),
                total_m5_image_model_contracts=sum(c['contracts'] for c in contracts.values()),
                full_m5_cells=sum(c['full_cells'] for c in contracts.values()),verified_random_masks=sum(
                    c['contracts']*50 for c in contracts.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    payload=(json.dumps(verify(a.evidence),indent=2,ensure_ascii=False)+'\n').encode()
    if a.out:
        a.out.write_bytes(payload)
    print(payload.decode(),end='')
