"""Independently replay outcome counts from publication archives and export paired comparisons."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import shutil

import numpy as np
from scipy.special import expit

from common import SCALE,TAUS,checked,digest,dump,freeze_check,gz_rows,load,read_csv,write_csv
from coverage import rate_fields
from secondary import write_rows


def eligible(row):
    return row['status']=='evaluated' and not row.get('boundary')


def compare_visual(out):
    index=load(out/'visual-run-index.json')
    independent=Counter()
    comparisons={}
    for r in index['runs']:
        file=checked(out/r['raw'],r['raw_sha256'])
        count=0
        cells=defaultdict(Counter)
        for v in gz_rows(file):
            count+=1
            key=v['f'],v['k'],TAUS[v['t']],v['lane']
            c=cells[key]
            c['allocated']+=1
            if not eligible(v):
                c['unresolved' if v.get('boundary') else v['status']]+=1
                continue
            d=all(x in (0,1) for x in v['single'])
            k=d and (v['joint'] is None or v['joint']>1)
            c['N']+=1
            c['D']+=d
            c['K']+=k
            if r['dataset']=='common' and v['k']==4 and v['f'] in ('top','fixed_vit'):
                observations=comparisons.setdefault((r['model'],v['f'],v['t']),{})
                if v['id'] in observations:
                    raise ValueError('duplicate common comparison image')
                observations[v['id']]=d,k
        if count!=r['case_count']:
            raise ValueError('published raw rows do not match batch totals')
        published=[v for v in read_csv(out/'visual-cells.csv') if (v['dataset'],v['model'])==(r['dataset'],r['model'])]
        for v in published:
            key=v['family'],int(v['k']),v['tau'],v['lane']
            c=cells[key]
            for name in ('allocated','N','D','K'):
                if int(v[name])!=c[name]:
                    raise ValueError('stale visual aggregate')
            independent[v['lane']]+=1
    pairs=[]
    for t,tau in enumerate(TAUS):
        anchor=comparisons['vit','fixed_vit',t]
        for model in ('oidv2','siglip'):
            for comparison,left,right in [
                ('across_models_fixed_vit',anchor,comparisons[model,'fixed_vit',t]),
                ('within_model_own_minus_fixed_vit',comparisons[model,'fixed_vit',t],comparisons[model,'top',t]),
            ]:
                common=[key for key in sorted(left.keys()&right.keys()) if left[key][0] and right[key][0]]
                data=np.array([int(right[key][1])-int(left[key][1]) for key in common])
                rng=np.random.default_rng(20261227+t)
                boot=[float(data[rng.integers(0,len(data),len(data))].mean()) for _ in range(2000)] if len(data) else []
                ci=np.quantile(boot,[.025,.975]).tolist() if boot else [None,None]
                pairs.append(dict(model=model,contrast=comparison,tau=tau,common_D=len(common),
                    left_K=sum(left[key][1] for key in common),right_K=sum(right[key][1] for key in common),
                    disappeared=int((data<0).sum()),emerged=int((data>0).sum()),
                    paired_delta=float(data.mean()) if len(data) else None,low=ci[0],high=ci[1]))
    write_csv(out/'visual-paired.csv',pairs)
    return dict(independent)


def package_secondary(local,out):
    path=local/'m6/summary.json'
    if not path.exists():
        return 0
    r=load(path)
    shutil.copyfile(checked(path.parent/'rows.jsonl.gz',r['raw_sha256']),out/'m6.raw.jsonl.gz')
    write_csv(out/'m6-controlled.csv',r['rows'])
    dump(out/'m6-summary.json',r)
    return len(r['rows'])


def audio(out):
    path=out/'audio-score-summary.json'
    if not path.exists():
        return None
    summary=load(path)
    cases=Counter()
    for row in gz_rows(checked(out/'audio-l0.raw.jsonl.gz',summary['raw_sha256']['audio-l0'])):
        x=row['f'],row['k'],row['t']
        cases[x,'allocated']+=1
        if row['status']!='evaluated':
            continue
        d=all(a in (0,1) for a in row['single'])
        cases[x,'N']+=1
        cases[x,'D']+=d
        cases[x,'K']+=d and (row['l0'] is None or row['l0']>1)
    for r in read_csv(out/'audio-cells.csv'):
        key=r['family'],int(r['k']),TAUS.index(r['tau'])
        if any(int(r[f])!=cases[key,f] for f in ('allocated','N','D','K')):
            raise ValueError('audio aggregate not supported by frozen archive')
    counter=defaultdict(Counter)
    for row in gz_rows(checked(out/'audio-l1.raw.jsonl.gz',summary['raw_sha256']['audio-l1'])):
        p=row['solution']
        for j,delta in enumerate((3*SCALE//20,3*SCALE//10)):
            c=counter[row['t'],j]
            c['N']+=1
            d=all(x is not None and x<=delta for x in row['single'])
            tag=p['decision'][j]
            c['D']+=d
            c[tag]+=1
            c['K']+=d and tag in ('over','infeasible')
            c['singleton_infeasible']+=None in row['single']
            c['joint_feasible_singleton_infeasible']+=None in row['single'] and tag!='infeasible'
            c['unresolved_in_D']+=d and tag=='uncertain'
            if 'lower' in p:
                c['valid_bound']+=1
                c['dual_gap_scaled_max']=max(c['dual_gap_scaled_max'],p['upper']-p['lower'])
    l1=[dict(tau=TAUS[t],delta=(.15,.30)[j],**rate_fields(c['N'],c['D'],c['K']),
             **{k:c[k] for k in ('within','over','infeasible','uncertain','valid_bound','unresolved_in_D',
                                'singleton_infeasible','joint_feasible_singleton_infeasible')},
             maximum_dual_gap=c['dual_gap_scaled_max']/SCALE) for (t,j),c in sorted(counter.items())]
    write_csv(out/'audio-l1-cells.csv',l1)
    return dict(l0_cells=summary['cells'],l1_cells=len(l1),fit=summary['fit_groups'],analysis=summary['evaluation_groups'])


def audio_provenance(local,out):
    from math import exp,fsum

    admissions=load(out/'audio-admission.json')
    manifest=checked(local/'audio-admitted-local.json',admissions['private_manifest_sha256'])
    shutil.copyfile(manifest,out/'audio-groups.json')
    data=load(manifest)
    media=local/'audio-media'
    records=[load(f) for f in sorted(media.glob('*.json'))]
    receipt=load(local/'audio-acquisition.json')
    if len(records)!=receipt['planned']:
        raise ValueError('audio acquisition records incomplete')
    result=out/'audio-transfer.raw.jsonl.gz'
    write_rows(result,records)
    dump(out/'audio-acquisition.json',dict(receipt,range_archive_sha256=digest(result),
        range_rows=sum(len(r['ranges']) for r in records),
        final_wav_bytes=sum(x.stat().st_size for x in media.glob('*.wav'))))
    score=load(out/'audio-score-summary.json')
    mids=[data['ast_output_indices'][mid] for mid in data['mids']]
    prior=local/'audio-scored'
    mapping={r['id']:r['group'] for r in data['fit']}
    keys=[]
    blocks=[]
    for path in sorted(prior.glob('fit-*.npz')):
        with np.load(checked(path,load(path.with_suffix('.json'))['sha256']),allow_pickle=False) as f:
            keys.extend(mapping[key] for key in f['ids'].tolist())
            blocks.append(f['scores'][:,mids].astype(float))
    matrix=np.concatenate(blocks)
    assignment=np.array([score['fold_keys'][g] for g in keys])
    results=[]
    for row in score['fit_reconstruction']:
        held=assignment==row['fold']
        used=matrix if row['fold'] is None else matrix[~held]
        test=matrix if row['fold'] is None else matrix[held]
        flat=used.ravel()
        mu=fsum(flat)/len(flat)
        sigma=(fsum((v-mu)**2 for v in flat)/len(flat))**.5
        expected=[1/(1+exp(-(v-mu)/sigma)) for v in test.ravel()]
        actual=expit((test.ravel()-row['mean'])/row['std'])
        error=float(np.abs(actual-expected).max())
        if error>1e-12 or len(used)!=row['fit_groups']:
            raise ValueError('audio independent calibration holdout reconstruction failed')
        results.append(dict(fold=row['fold'],fit_rows=len(used),reconstructed_rows=len(test),max_abs_error=error))
    dump(out/'audio-calibration-check.json',dict(freeze=score['freeze'],checks=results))


def report(local,out):
    freeze_check()
    vis=compare_visual(out)
    m6=package_secondary(local,out)
    f=load(out/'m5-fit-summary.json')
    anti=load(out/'anti4-summary.json')
    if anti['cases']!=8700 or anti['mismatches'] or anti['joint_feasible']-anti['joint_feasible_singleton_infeasible']!=anti['structure_eligible']:
        raise ValueError('anti-4 independent proof incomplete')
    l1=list(read_csv(out/'l1-cells.csv'))
    if len(l1)!=36 or any(sum(int(r[k]) for k in ('within','over','infeasible','uncertain'))!=int(r['N']) for r in l1):
        raise ValueError('L1 status counts not reconciled')
    for key,desc in f['raw_sha256'].items():
        checked(out/f'{key}.raw.jsonl.gz',desc)
    audio_provenance(local,out)
    result=dict(visual=vis,visual_candidate_remaining=113-vis['candidate113'],own_and_fixed_visual_count=sum(vis.values()),
                additional_visual_independent_fit_cells=f['independent_fit_cells'],anti4=anti['cases'],
                secondary_L1_visual_cells=len(l1),m5_contract_cases=f['withdrawal_contract_cases'],
                m6_exploratory_cells=m6,audio=audio(out),frozen_tree_verified=True)
    dump(out/'delivery.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('local','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    report(args.local,args.out)
