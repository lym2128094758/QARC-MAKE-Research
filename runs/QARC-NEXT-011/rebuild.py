"""Reconstruct archive statistics from individual records without generator imports."""
import argparse
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np

from io11 import DELTA,SCALE,T,bound,csv_out,digest,dump,e,interval,read,rows,table
import csv
import gzip


def l0_outcome(row,field):
    if row.get('boundary'):
        return 'numerical_unresolved',False,False
    status=row.get('status','evaluated')
    if status!='evaluated':
        return status,False,False
    d=all(x in (0,1) for x in row['single'])
    return status,d,d and (row[field] is None or row[field]>1)


def accumulate(c,row,field):
    c['allocated']+=1
    status,d,k=l0_outcome(row,field)
    if status!='evaluated':
        c[status]+=1
        return d,k
    c['N']+=1
    c['D']+=d
    c['K']+=k
    sf=any(x is None for x in row['single'])
    jf=row[field] is None
    c['joint_infeasible']+=jf
    c['singleton_infeasible']+=sf
    c['joint_feasible_singleton_infeasible']+=sf and not jf
    c['joint_infeasible_in_D']+=d and jf
    f=row.get('anti',row.get('antichain'))
    c['anti_K']+=k and bool(f)
    c['unknown_anti_K']+=k and f is None
    return d,k


def verify_columns(raw,archived,fields):
    for key in fields:
        if key in archived and archived[key] not in ('',None) and int(archived[key])!=raw[key]:
            raise ValueError(f'archive and published counter differ on {key}: {archived}')
    for label,num,den in [('D_N','D','N'),('K_N','K','N'),('K_D','K','D')]:
        published=archived.get(label)
        if published not in ('',None):
            d=raw[den]
            if not d or abs(raw[num]/d-float(published))>1e-10:
                raise ValueError(f'{label} mismatch in {archived}')
        if published not in ('',None) and archived.get(label+'_lo') not in ('',None):
            values=interval(raw[num],raw[den])
            if any(abs(v-float(archived[label+s]))>1e-10 for v,s in zip(values,('_lo','_hi'),strict=True)):
                raise ValueError(f'{label} interval differs')


def rates(c):
    output={}
    for name,k,n in [('D_N','D','N'),('K_D','K','D'),('K_N','K','N'),('antichain_share','anti_K','K')]:
        output[name]=c[k]/c[n] if c[n] else None
        output[name+'_Wilson95']=interval(c[k],c[n])
    if c['unknown_anti_K']:
        output.update(antichain_share=None,antichain_share_Wilson95=None)
    return output


def reconstruct_l0(pub):
    results=[]
    unique=[]
    audits=Counter()
    sources=[]
    previous=read(pub/'visual-run-index.json')
    for lane in previous['runs']:
        sources.append((lane['dataset'],lane['model'],bound(pub/lane['raw'],lane['raw_sha256']),'joint'))
    sources.extend([
        ('old_independent','mix',bound(pub/'independent-fit.raw.jsonl.gz',
         read(pub/'m5-fit-summary.json')['raw_sha256']['independent-fit']),'joint'),
        ('audio','ast',bound(pub/'audio-l0.raw.jsonl.gz',
         read(pub/'audio-score-summary.json')['raw_sha256']['audio-l0']),'l0'),
    ])
    reference={}
    for file,d in [('visual-cells.csv',None),('independent-fit-cells.csv','old_independent'),('audio-cells.csv','audio')]:
        for r in table(pub/file):
            group=(d or r['dataset'],r.get('model','ast'),r.get('family','top'),
                   int(r.get('k',4)),r.get('lane',d),T.index(r['tau']))
            if group in reference:
                raise ValueError(f'duplicate published cell {group}')
            reference[group]=r
    for ds,model,file,field in sources:
        counts=defaultdict(Counter)
        ranks=defaultdict(dict)
        seen=set()
        for r in rows(file):
            f=r.get('f','top')
            k=r.get('k',4)
            lane=r.get('lane',ds)
            row_model=r.get('model',model)
            key=ds,row_model,f,k,lane,r['t']
            unit=r.get('group',r['id'])
            index=key,unit
            if index in seen:
                raise ValueError(f'duplicate source row: {key} {unit}')
            seen.add(index)
            c=counts[key]
            d,positive=accumulate(c,r,field)
            if l0_outcome(r,field)[0]!='evaluated':
                continue
            query=r.get('q',r.get('query'))
            if len(set(query))!=len(query) or len(r['single'])!=len(query):
                raise ValueError('row invalid query shape')
            b=unit,tuple(sorted(query))
            flags=ranks[key[:-1]].setdefault(b,[False,False,r.get('anti',r.get('antichain'))])
            flags[0]|=d
            flags[1]|=positive
        for key,c in sorted(counts.items()):
            raw=c.copy()
            raw['unresolved']=raw['numerical_unresolved']
            raw['finite_D']=c['D']-c['joint_infeasible_in_D']
            raw['finite_K']=c['K']-c['joint_infeasible_in_D']
            r=reference.pop(key)
            verify_columns(raw,r,('allocated','N','D','K','joint_infeasible','singleton_infeasible','empty','unmatched','anti_K',
                'numerical_unresolved','unresolved','joint_feasible_singleton_infeasible','joint_infeasible_in_D','finite_D','finite_K'))
            results.append(dict(dataset=key[0],model=key[1],family=key[2],k=key[3],lane=key[4],tau=T[key[5]],counts=dict(c),**rates(c)))
            audits['l0_rows']+=c['allocated']
        for key,b in sorted(ranks.items()):
            c=Counter(N=len(b))
            for d,k,anti in b.values():
                c['D']+=d
                c['K']+=k
                c['anti_K']+=k and bool(anti)
            identifiable=all(x[2] is not None for x in b.values())
            values=rates(c)
            if not identifiable:
                values.update(antichain_share=None,antichain_share_Wilson95=None)
            unique.append(dict(dataset=key[0],model=key[1],family=key[2],k=key[3],lane=key[4],
                               counts=dict(c),antichain_identifiable=identifiable,**values))
    if reference:
        raise ValueError(f'published rows without archival outcomes: {list(reference)[:4]}')
    return results,unique,audits


def reconstruct_l1(pub):
    sources=[]
    for f in read(pub/'l1-run-index.json'):
        name=f['file'].removesuffix('.raw.jsonl.gz')
        _,ds,model=name.split('-')
        sources.append((ds,model,bound(pub/f['file'],f['sha256'])))
    audio=read(pub/'audio-score-summary.json')
    sources.append(('audio','ast',bound(pub/'audio-l1.raw.jsonl.gz',audio['raw_sha256']['audio-l1'])))
    ref={}
    for p in ('l1-cells.csv','audio-l1-cells.csv'):
        for r in table(pub/p):
            key=r.get('dataset','audio'),r.get('model','ast'),T.index(r['tau']),float(r['delta'])
            if key in ref:
                raise ValueError('duplicate L1 table key')
            ref[key]=r
    out=[]
    unique=[]
    check=Counter()
    for ds,model,path in sources:
        totals=defaultdict(Counter)
        bundles=defaultdict(dict)
        seen=set()
        for r in rows(path):
            idx=r.get('group',r['id']),r['t']
            if idx in seen:
                raise ValueError('duplicate L1 row')
            seen.add(idx)
            s=r['solution'] if ds=='audio' else r['joint']
            query=r.get('q',r.get('query'))
            if len(set(query))!=len(query) or len(r['single'])!=len(query):
                raise ValueError('invalid L1 query shape')
            key=idx[0],tuple(sorted(query))
            for j,cutoff in enumerate(DELTA):
                c=totals[r['t'],j]
                d=all(v is not None and v<=cutoff for v in r['single'])
                status=s['decision'][j]
                if 'lower' in s:
                    expect='within' if s['upper']<=cutoff else ('over' if s['lower']>cutoff else 'uncertain')
                    if expect!=status or s['lower']>s['upper']:
                        raise ValueError('stored L1 interval does not certify its own decision')
                c['N']+=1
                c['D']+=d
                event=d and status in ('over','infeasible')
                c['K']+=event
                c['unknown_anti_K']+=event
                support=bundles[j].setdefault(key,[False,False])
                support[0]|=d
                support[1]|=event
                c[status]+=1
                c['unresolved_in_D']+=d and status=='uncertain'
                c['singleton_infeasible']+=None in r['single']
                c['joint_feasible_singleton_infeasible']+=None in r['single'] and status!='infeasible'
                c['verified_certificate']+='lower' in s
                c['valid_bound']+='lower' in s
            check['l1_records']+=1
        for (t,j),c in sorted(totals.items()):
            val=DELTA[j]/SCALE
            r=ref.pop((ds,model,t,val))
            verify_columns(c,r,('N','D','K','infeasible','over','within','uncertain','verified_certificate','valid_bound',
                                'unresolved_in_D','singleton_infeasible','joint_feasible_singleton_infeasible'))
            out.append(dict(dataset=ds,model=model,tau=T[t],delta=val,counts=dict(c),**rates(c)))
        for j,entries in sorted(bundles.items()):
            c=Counter(N=len(entries),D=sum(d for d,k in entries.values()),K=sum(k for d,k in entries.values()))
            c['unknown_anti_K']=c['K']
            result={k:v for k,v in rates(c).items() if not k.startswith('antichain_share')}
            unique.append(dict(layer='L1',dataset=ds,model=model,family='top',k=4,lane='primary',delta=DELTA[j]/SCALE,
                               counts=dict(c),antichain_identifiable=False,**result))
    if ref:
        raise ValueError('L1 unpublished sources differ from expected')
    return out,unique,check


def reused(repo,pub,current):
    """Reconcile the exact 113 missing keys and verify all 13 reused primary-design cells."""
    source=e(repo,'009')/'coverage.csv'
    model_key={'oidv2_resnet101':'oidv2','vit':'vit','rn50':'rn50','siglip':'siglip'}
    prior=set()
    normalized=[]
    for r in table(source):
        if r['status']!='missing' or not r['estimated_evaluations']:
            continue
        model=model_key[r['mapping']]
        dataset='coco' if r['dataset']=='COCO-Stuff' else ('common' if model=='oidv2' else 'old601')
        k=0 if r['query_family']=='threshold' else int(r['k'])
        key=(dataset,model,r['query_family'],k,r['tau'])
        if key in prior:
            raise ValueError('duplicate old gap key after correcting transposed fields')
        prior.add(key)
        normalized.append(dict(dataset=dataset,model=model,query=r['query_family'],k=k,tau=r['tau'],
                               mapping=r['model'],legacy_model_column_transposed=True))
    found={(r['dataset'],r['model'],r['family'],r['k'],r['tau']) for r in current if r['lane']=='candidate113'}
    if prior!=found or len(prior)!=113:
        raise ValueError('candidate coverage keys changed across NEXT-009 and NEXT-010')
    stats=defaultdict(Counter)
    old=e(repo,'003')
    archive=old/'top4-results.csv.gz'
    with gzip.open(archive,'rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if (r['model'],r['family'])!=('siglip','top'):
                continue
            row=dict(single=[None if x=='infeasible' else int(x) for x in r['revised_singleton_L0'].split()],
                     l0=None if r['revised_joint_L0']=='infeasible' else int(r['revised_joint_L0']),
                     anti=r['is_antichain']=='1')
            accumulate(stats['old601','siglip',4,r['tau']],row,'l0')
    test=[r for r in table(old/'diagnostic.csv') if (r['model'],r['family'],r['k'],r['view'])==('siglip','top','4','revised')]
    records=[]
    for r in test:
        c=stats['old601','siglip',4,f'{float(r["tau"]):.2f}']
        verify_columns(c,r,('N','D','K'))
        records.append(dict(dataset='old601',model='siglip',k=4,tau=f'{float(r["tau"]):.2f}',counts=dict(c),
                           source='runs/QARC-NEXT-003/evidence/top4-results.csv.gz',**rates(c)))
    coco=e(repo,'007B')
    for model in ('vit','rn50'):
        for r in rows(coco/f'{model}-per-image.jsonl.gz'):
            if r['mapping']!='standardized':
                continue
            accumulate(stats['coco',model,r['k'],T[r['t']]],r,'l0')
        for r in table(coco/'cells.csv'):
            if (r['model'],r['mapping'],r['semantics'])!=(model,'standardized','corrected'):
                continue
            tau=f'{float(r["tau"]):.2f}'
            c=stats['coco',model,int(r['k']),tau]
            verify_columns(c,r,('N','D','K'))
            records.append(dict(dataset='coco',model=model,k=int(r['k']),tau=tau,counts=dict(c),
                                source=f'runs/QARC-NEXT-007B/evidence/{model}-per-image.jsonl.gz',**rates(c)))
    if len(records)!=13:
        raise ValueError('wrong number of independently checked reuse cells')
    return records,normalized


def paired(data,seed):
    v=np.asarray(data,dtype=float)
    if not len(v):
        return None,None
    rng=np.random.default_rng(seed)
    sample=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]
    return float(v.mean()),np.quantile(sample,[.025,.975]).tolist()


def m6(repo,pub):
    prev=e(repo,'008')
    source={r['id']:r for r in rows(prev/'m6-q0-own.jsonl.gz')}
    ref=read(prev/'m6-summary.json')
    clean={}
    result=[]
    jpeg_order=sorted(source)
    jpeg_pick=np.random.default_rng(20261227).integers(0,len(jpeg_order),size=(2000,len(jpeg_order)),dtype=np.int32)
    for quality in (0,90,50,20):
        for track in ('fixed_clean','own'):
            k=f'q{quality}-{track}'
            path=prev/f'm6-{k}.jsonl.gz'
            check=ref['row_hashes'].get(k)
            if isinstance(check,str):
                bound(path,check)
            text=list(rows(path))
            if {r['id'] for r in text}!=source.keys():
                raise ValueError('JPEG cohort no longer matches paired clean axis')
            c=Counter()
            paired_by_id={}
            support=set()
            for r in text:
                key=r['id'],track
                d,h=accumulate(c,r,'l0')
                if quality==0:
                    clean[key]=d,h
                elif d and clean[key][0]:
                    support.add(r['id'])
                    paired_by_id[r['id']]=int(h)-int(clean[key][1])
            row=next(r for r in table(prev/'m6-table.csv') if int(r['quality'])==quality and r['track']==track)
            verify_columns(c,row,('N','D','K','joint_infeasible'))
            if quality:
                shared=np.array([key in support for key in jpeg_order])
                diff=np.array([paired_by_id.get(key,0) for key in jpeg_order],dtype=np.int8)
                each_d=shared[jpeg_pick].sum(axis=1)
                each_k=diff[jpeg_pick].sum(axis=1)
                ci=np.quantile(each_k[each_d>0]/each_d[each_d>0],[.025,.975]).tolist()
                mean=float(diff.sum()/len(support))
                reference_ci=[float(row['ci_low']),float(row['ci_high'])]
                if (len(support)!=int(row['common_D']) or abs(mean-float(row['common_D_delta']))>1e-12
                    or max(abs(a-b) for a,b in zip(ci,reference_ci,strict=True))>1e-12):
                    raise ValueError('JPEG paired common denominator or full-cohort cluster interval mismatch')
                result.append(dict(kind='JPEG',level=f'Q{quality}',query=track,N=c['N'],D=c['D'],K=c['K'],
                    common_D=len(support),delta=mean,ci=ci,archive_ci=reference_ci,
                    interval_seed=20261227,resampling='full paired image cohort, recompute common eligibility per draw'))
    clean={}
    c=defaultdict(Counter)
    difference=defaultdict(list)
    m6=read(pub/'m6-summary.json')
    for r in rows(bound(pub/'m6.raw.jsonl.gz',m6['raw_sha256'])):
        key=r['id'],r['track']
        arm=r['arm'],r['track']
        d,h=accumulate(c[arm],r,'joint')
        if d!=r['D'] or h!=r['K']:
            raise ValueError('saved M6 outcome bits do not match raw counts')
        if r['arm']=='clean':
            clean[key]=d,h
        elif d and clean[key][0]:
            difference[arm].append(int(h)-int(clean[key][1]))
    rng=np.random.default_rng(20261227)
    for r in table(pub/'m6-controlled.csv'):
        arm=r['perturbation'],r['query']
        verify_columns(c[arm],r,('N','D','K','joint_feasible_singleton_infeasible'))
        diff=np.array(difference[arm])
        stats=[diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(2000)]
        ci=np.quantile(stats,[.025,.975]).tolist()
        if len(diff)!=int(r['common_D']) or max(abs(a-b) for a,b in zip([float(diff.mean()),*ci],
           [float(r[k]) for k in ('paired_delta','paired_CI_low','paired_CI_high')],strict=True))>1e-12:
            raise ValueError('controlled perturbation paired summary differs')
        result.append(dict(kind='controlled',level=arm[0],query=arm[1],N=int(r['N']),D=int(r['D']),K=int(r['K']),
                           common_D=len(diff),delta=float(diff.mean()),ci=ci,interval_seed=20261227))
    return result


def ap(values):
    positive=sum(x[0] for x in values)
    if not positive or positive==len(values):
        return None,None
    tp=sum(y for y,s in values if s>=SCALE//2)
    f1=2*tp/(positive+sum(v>=SCALE//2 for _,v in values))
    prev=0
    hit=total=0
    value=0.
    for score,group in groupby(sorted(values,key=lambda r:-r[1]),key=lambda r:r[1]):
        batch=list(group)
        total+=len(batch)
        hit+=sum(y for y,_ in batch)
        value+=(hit-prev)/positive*hit/total
        prev=hit
    return f1,value


def m5(repo,pub):
    paths=[]
    for dataset in ('old','coco'):
        for delta in (0,1):
            paths.append((dataset,delta,e(repo,'008')/f'{dataset}-m5-delta{delta}.jsonl.gz'))
    paths.append(('common',None,bound(pub/'m5-common.raw.jsonl.gz',read(pub/'m5-fit-summary.json')['raw_sha256']['m5-common'])))
    states=defaultdict(list)
    for ds,delta,path in paths:
        for r in rows(path):
            labels={int(k):{'direct_positive':1,'explicit_negative':0}.get(v,v) for k,v in r['labels'].items()}
            labels={k:v for k,v in labels.items() if v in (0,1)}
            group=ds,r.get('model','vit'),r.get('delta',delta)
            states[group].append((r['id'],r.get('query',r.get('q')),labels,r.get('results',r.get('policies'))))
    agg=[]
    for ds,model,delta in sorted(states):
        observations=states[ds,model,delta]
        if len({row[0] for row in observations})!=len(observations):
            raise ValueError('M5 image duplicated')
        scores=defaultdict(list)
        support=defaultdict(Counter)
        efforts=defaultdict(list)
        ref=defaultdict(list)
        coverage=Counter()
        for _,q,labels,policy in observations:
            if len(policy['random'])!=50:
                raise ValueError('M5 repeat count not 50')
            keep=dict.fromkeys(('exact','lowest','violation','random'))
            for key in ('exact','lowest','violation','random'):
                rr=policy[key] if key=='random' else [policy[key]]
                valid=[x for x in rr if x and x['status']=='feasible']
                efforts[key].append(float(np.mean([len(x['removed']) for x in valid])) if valid else None)
                sets=[]
                for x in valid:
                    remaining=sorted(set(q)-set(x['removed']))
                    sets.append(dict(zip(remaining,x['displayed'],strict=True)))
                coverage[key+'_policy_sum']+=sum(bool(set(labels)&set(items)) for items in sets)/(len(rr) or 1)
                keep[key]=sets if len(sets)==len(rr) else [dict()]
            common=set(labels)
            for key in ('exact','lowest','violation'):
                common.intersection_update(keep[key][0])
            all_random=common.intersection(*(set(k) for k in keep['random']))
            coverage['original_query_cells']+=len(q)
            coverage['known_cells']+=len(labels)
            coverage['common_deterministic_cells']+=len(common)
            coverage['common_all_random_cells']+=len(all_random)
            coverage['images_common_deterministic']+=bool(common)
            coverage['images_common_all_random']+=bool(all_random)
            for key in ('exact','lowest','violation'):
                for mid in common:
                    scores[key].append((labels[mid],keep[key][0][mid],mid))
                    support[key][mid,labels[mid]]+=1
        for method in ('exact','lowest','violation','random'):
            current=efforts[method]
            diffs=[b-a for a,b in zip(efforts['exact'],current,strict=True) if a is not None and b is not None]
            delta_vs_exact,ci=paired(diffs,20261227)
            indices=sorted({x[0] for x in support[method]})
            labels=[dict(node=mid,positives=support[method][mid,1],negatives=support[method][mid,0]) for mid in indices]
            f1,a=ap([(y,s) for y,s,_ in scores[method]])
            legal=[x for x in labels if x['positives'] and x['negatives']]
            macro=[ap([(y,s) for y,s,i in scores[method] if i==x['node']])[1] for x in legal]
            agg.append(dict(dataset=ds,model=model,delta=delta,method=method,images=len(observations),
                mean_withdrawn=float(np.mean([x for x in current if x is not None])),
                independent_group_delta=delta_vs_exact,independent_group_CI=ci,
                mask_counts=dict(coverage),per_policy_known_bundle_coverage=coverage[method+'_policy_sum']/len(observations),
                deterministic_common_f1=f1,micro_ap=a,
                map=float(np.mean(macro)) if macro else None,per_class=labels,independent_random_units=len(observations)))
    archived={(r['model'],int(r['retained_delta']),r['method']):r for r in table(pub/'m5-common.csv')}
    for row in agg:
        if row['dataset']!='common':
            continue
        r=archived[row['model'],row['delta'],row['method']]
        if abs(float(r['mean_withdrawn'])-row['mean_withdrawn'])>1e-12:
            raise ValueError('mean withdrawal recomputation differs')
        if int(r['common_all_random'])!=row['mask_counts']['common_all_random_cells']:
            raise ValueError('random common mask recomputation differs')
    return agg


def run(repo,out):
    start=perf_counter()
    pub=e(repo,'010')
    v,u,n=reconstruct_l0(pub)
    l,ul,m=reconstruct_l1(pub)
    archived,normalized=reused(repo,pub,v)
    images=m6(repo,pub)
    withdrawals=m5(repo,pub)
    unique=[dict(layer='L0',**r) for r in u]+ul
    data=dict(L0=v,verified_reuse=archived,unique_bundles=unique,L1=l,M5=withdrawals,M6=images,
              source_scope='independently reconstructed from archived sample records, no generation imports',
              counters=dict(n+m,verified_cells=len(v)+len(l),raw_rows_seconds=perf_counter()-start))
    dump(out/'tables-rebuilt.json',data)
    csv_out(out/'l0-rebuilt.csv',[dict({k:v for k,v in r.items() if k!='counts'},**r['counts']) for r in v])
    csv_out(out/'unique-bundles.csv',[dict({k:v for k,v in r.items() if k!='counts'},**r['counts']) for r in unique])
    csv_out(out/'candidate-keys-normalized.csv',normalized)
    print(data['counters'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    run(args.repo,args.out)
