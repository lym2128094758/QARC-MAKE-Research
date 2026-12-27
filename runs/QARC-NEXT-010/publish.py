"""Verify the locked accounting and export Git-sized raw results and aggregate evidence."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np

from common import HERE,checked,digest,dump,evidence,freeze_check,gz_rows,load,read_csv,write_csv
from visual import cells,datasheet

VISUAL=(('old601','siglip'),('common','oidv2'),('common','vit'),('common','siglip'),
        ('coco','vit'),('coco','rn50'),('coco','siglip'))


def compact_payload(root,batches,out):
    temp=out.with_suffix('.part')
    with temp.open('wb') as dest:
        for b in batches:
            with checked(root/b['file'],b['sha256']).open('rb') as src:
                shutil.copyfileobj(src,dest,1024**2)
    temp.replace(out)


def published_asset_audit(assets,local,out):
    prior=load(evidence('006')/'input-audit.json')
    old_labels=load(evidence('003')/'full-inputs.json')
    coco=load(evidence('007B')/'cohort-summary.json')
    statuses={}
    data_paths={}
    for model in ('vit','rn50','siglip'):
        e=load(evidence('006')/f'{model}-full-inference.json')
        p=assets/f'QARC-NEXT-006/{model}-full/scores.npz'
        data=datasheet(checked(p,e['scores_sha256']),1000)
        statuses[model]=dict(ids=len(data['ids']),axis=len(data['mids']),scores_sha256=e['scores_sha256'])
    for role in ('old','fit'):
        p=local/f'resnet-{role}'
        e=load(p/'summary.json')
        checked(p/'scores.npz',e['sha256'])
        data_paths[role]=e
    ref=load(evidence('009')/'supervised-train-overlap.json')
    dump(out/'visual-input-audit.json',dict(
         old_image_axis=old_labels['images'],old_labels=old_labels['label_counts'],old_folds=old_labels['fold_counts'],
         independent_fit_existing=statuses,independent_fit_previous_audit=prior.get('identity',{}),
         supervised=data_paths,coco_cohort=coco,
         supervised_train_source=dict(rows=ref['scanned_v2_train_rows'],old=ref['old_validation']['overlap_counts'],
             fit=ref['independent_fit_validation']['overlap_counts'],visual_near_duplicate='unknown; no decoded training media'),
         frozen_next007_access='none',
         hashes=dict(old_manifest=digest(evidence('002')/'images.csv'),
                     fit_manifest=digest(evidence('005')/'holdout-full-validation-manifest.csv'),
                     coco_manifest=digest(evidence('007B')/'cohort.jsonl.gz'),
                     coverage_previous=digest(evidence('009')/'coverage.csv'))))


def visual(assets,local,out):
    stats=[]
    index=[]
    assert len({(ds,m,f,k,t) for ds,m in VISUAL for f,k,t,scope in cells(ds,m) if scope=='candidate113'})==113
    for ds,model in VISUAL:
        root=local/f'{ds}-{model}-matrix'
        report=load(root/'summary.json')
        key={(r['family'],r['k'],r['tau'],r['lane']) for r in report['summary']}
        from common import TAUS
        if key!={(f,k,TAUS[t],scope) for f,k,t,scope in cells(ds,model)}:
            raise ValueError('unaccounted or duplicate visual cell')
        reports=report['summary']
        counts=Counter()
        audits=Counter()
        for read in report['batches']:
            audits.update(read['audit'])
            for raw in gz_rows(checked(root/read['file'],read['sha256'])):
                key=raw['f'],raw['k'],TAUS[raw['t']],raw['lane']
                counts[key,'allocated']+=1
                if raw['status']!='evaluated' or raw['boundary']:
                    continue
                counts[key,'N']+=1
                good=all(x in (0,1) for x in raw['single'])
                counts[key,'D']+=good
                counts[key,'K']+=good and (raw['joint'] is None or raw['joint']>1)
        for row in reports:
            key=tuple(row[k] for k in ('family','k','tau','lane'))
            if any(row[k]!=counts[key,k] for k in ('allocated','N','D','K')):
                raise ValueError('raw replay counts differ')
        payload=out/f'{ds}-{model}-l0.raw.jsonl.gz'
        compact_payload(root,report['batches'],payload)
        index.append(dict(dataset=ds,model=model,cells=len(reports),raw=payload.name,raw_sha256=digest(payload),
            batch_hashes=[r['sha256'] for r in report['batches']],case_count=report['case_count'],audit=dict(audits),
            elapsed_seconds=report['elapsed_seconds'],topology=report['topology'],calibration=report['calibration']))
        stats.extend(reports)
    totals=Counter(r['lane'] for r in stats)
    volumes=Counter()
    for row in stats:
        volumes[row['lane']]+=row['allocated']
    if totals!={'candidate113':113,'common_own_extra':6,'common_fixed':9} or volumes['candidate113']!=400876:
        raise ValueError('candidate counts do not reconcile with NEXT-009 design')
    write_csv(out/'visual-cells.csv',stats)
    dump(out/'visual-run-index.json',dict(freeze=load(local/'common-vit-matrix/summary.json')['identity']['freeze'],
        cells=dict(totals),allocations=dict(volumes),historical_reuse_in_candidate_lanes=dict(old_siglip=3,coco_vit_rn50=10),
        not_applicable_coco_shared_descendant=9,unmatched_allocations=sum(r['unmatched'] for r in stats),
        numerical_unresolved=sum(r['numerical_unresolved'] for r in stats),runs=index))
    published_asset_audit(assets,local,out)
    print('Visual',dict(totals),dict(volumes),flush=True)


def secondary(local,out):
    anti=local/'anti4'
    if (anti/'summary.json').exists():
        r=load(anti/'summary.json')
        target=out/'anti4.raw.jsonl.gz'
        compact_payload(anti,r['shards'],target)
        dump(out/'anti4-summary.json',dict(r,archive_sha256=digest(target)))
    ab=local/'ablation'
    if (ab/'summary.json').exists():
        r=load(ab/'summary.json')
        f=checked(ab/'rows.jsonl.gz',r['raw_sha256'])
        shutil.copyfile(f,out/'ablation.raw.jsonl.gz')
        dump(out/'ablation-summary.json',r)
        write_csv(out/'ablation-cells.csv',r['rows'])
    matrix=[]
    index=[]
    for base in sorted(local.glob('l1-*')):
        if not (base/'summary.json').exists():
            continue
        r=load(base/'summary.json')
        f=out/f'{base.name}.raw.jsonl.gz'
        compact_payload(base,r['parts'],f)
        index.append(dict(file=f.name,sha256=digest(f),wall_seconds=r['elapsed_seconds']))
        matrix.extend(r['rows'])
    if matrix:
        write_csv(out/'l1-cells.csv',matrix)
        dump(out/'l1-run-index.json',index)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--secondary-only',action='store_true')
    args=p.parse_args()
    freeze_check()
    local=args.assets/HERE.name
    if not args.secondary_only:
        visual(args.assets,local,args.out)
    secondary(local,args.out)
