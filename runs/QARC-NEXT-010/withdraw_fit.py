"""Extend withdrawals and out-of-cohort calibration on the already frozen visual common axis."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from common import TAUS,bound,checked,digest,dump,evidence,gz_rows,load,write_csv
from comparison import classification
from coverage import rate_fields
from diagnose import SCALE,TAUS as GRID,Scores
from reanalyse import EdgeBoxes
from repair import greedy,m5,project
from secondary import write_rows
from verify_saved import verified_witness,certified_projection
from visual import align,datasheet,inputs,raw_enum


def heldout(assets,local,model,ids,graph):
    if model=='oidv2':
        fit_dir=local/'resnet-fit'
        old_dir=local/'resnet-old'
        fit_hash=load(fit_dir/'summary.json')['sha256']
        old_hash=load(old_dir/'summary.json')['sha256']
        fit_path=fit_dir/'scores.npz'
        old_path=old_dir/'scores.npz'
    else:
        fit_path=assets/f'QARC-NEXT-006/{model}-full/scores.npz'
        fit_hash=load(evidence('006')/f'{model}-full-inference.json')['scores_sha256']
        if model=='vit':
            old_path=assets/'public-rebuild-v1/predictions/vit-full/scores.npz'
            old_hash=load(evidence('003')/'full-inputs.json')['inputs']['predictions/vit-full/scores.npz']
        else:
            old_path=assets/'QARC-NEXT-003/siglip-full/scores.npz'
            old_hash=load(evidence('003')/'siglip-full-summary.json')['npz_sha256']
    fit=datasheet(checked(fit_path,fit_hash),1000)
    old=datasheet(checked(old_path,old_hash),3000)
    if set(fit['ids'].tolist())&set(ids):
        raise ValueError('independent calibration crossed holdout IDs')
    x=align(fit,fit['ids'].tolist(),list(graph.mids),'logits').astype(float)
    mu,sd=float(x.mean()),float(x.std(ddof=0))
    ref_mu=fsum(x.ravel())/x.size
    ref_sd=(fsum((u-ref_mu)**2 for u in x.ravel())/x.size)**.5
    if max(abs(mu-ref_mu),abs(sd-ref_sd))>1e-12:
        raise ValueError('independent calibration reconstruction failed')
    v=expit((align(old,ids,list(graph.mids),'logits').astype(float)-mu)/sd)
    return v,dict(mu=mu,sd=sd,fit_n=1000,score_sha=old_hash,fit_sha=fit_hash,
                  max_moment_delta=max(abs(mu-ref_mu),abs(sd-ref_sd)))


def min_withdraw(state,q,tau,delta,boxes):
    for count in range(len(q)+1):
        for dropped in combinations(q,count):
            keep=[j for j in q if j not in dropped]
            val,_=raw_enum(state.s,keep,tau,state.g,boxes.layers)
            if val is not None and val<=delta:
                return count
    return None


def run(assets,local,out,ref):
    bound('m5-freeze.json',ref)
    begun=perf_counter()
    base=assets/'public-rebuild-v1'
    raw_l=base/'labels.npz'
    expected=load(evidence('003')/'full-inputs.json')['inputs']['labels.npz']
    with np.load(checked(raw_l,expected),allow_pickle=False) as f:
        lab={k:f[k] for k in ('ids','mids','labels')}
    fits={}
    fit_metrics=[]
    fit_rows=[]
    table=[]
    m5_rows=[]
    repair_rows=[]
    m5_raw_stats=Counter()
    for model in ('vit','siglip','oidv2'):
        ids,g,scored,_,_=inputs(assets,local,'common',model)
        boxes=EdgeBoxes(g.n,list(zip(g.ep.tolist(),g.ec.tolist(),strict=True)))
        values=np.rint(np.ldexp(scored,40)).astype(np.int64)*25
        iid_pos={key:i for i,key in enumerate(ids)}
        labels=align(lab,ids,list(g.mids),'labels')
        H=local/f'common-{model}-matrix'
        matrix=load(H/'summary.json')
        for b in matrix['batches']:
            for r in gz_rows(checked(H/b['file'],b['sha256'])):
                if r['f']!='top' or r['k']!=4 or r['t']!=1 or r['status']!='evaluated' or r['boundary']:
                    continue
                if not all(a in (0,1) for a in r['single']) or r['joint'] is None or r['joint']<=1:
                    continue
                index=iid_pos[r['id']]
                q,tau=r['q'],GRID[1]
                state=Scores(g,values[index])
                estim=m5(state,q,tau,index,r['id'])
                for delta,policy in estim.items():
                    check=min_withdraw(state,q,tau,delta,boxes)
                    exact=policy['exact']
                    if check!=(len(exact['removed']) if exact['status']=='feasible' else None):
                        raise ValueError('independent M5 withdrawal optimum failed')
                    for item in [policy[k] for k in ('exact','lowest','violation')]+policy['random']:
                        if item['status']=='feasible':
                            verified_witness(state,q,tau,item,withdrawal=True)
                            if len(item['edits'])>delta or len(item['removed'])<check:
                                raise ValueError('M5 policy witness or edit budget failed')
                            m5_raw_stats['verified_witness']+=1
                    m5_rows.append(dict(id=r['id'],model=model,delta=delta,query=q,l0=r['joint'],lower=max(0,r['joint']-delta),
                         minimum_exact=check,labels={str(k):int(labels[index,k]) for k in q},results=policy))
                p=project(state,q,tau)
                certified_projection(state,q,tau,p)
                repair_rows.append(dict(id=r['id'],model=model,joint_optimum=r['joint'],q=q,
                    greedy=greedy(state,q,tau),confidence=greedy(state,q,tau,confidence=True),projection=p))
        independent,fits[model]=heldout(assets,local,model,ids,g)
        grids=np.rint(np.ldexp(independent,40)).astype(np.int64)*25
        counters=defaultdict(Counter)
        for i,key in enumerate(ids):
            state=Scores(g,grids[i])
            q=np.lexsort((g.lex,-grids[i]))[:4].tolist()
            gap=grids[i,g.c]-grids[i,g.p]-g.d
            for t,tau in enumerate(GRID):
                opt,changes=state.l0(q,tau)
                single=state.singletons(q,tau,False)
                c=counters[t]
                boundary=any(np.any(np.abs(gap-b)<=25) for b in (0,tau,2*tau))
                if i<100:
                    refx,edits=raw_enum(state.s,q,tau,g,boxes.layers)
                    if refx!=opt or (edits and tuple(changes) not in edits):
                        raise ValueError('independent held-out calibration lane verifier failed')
                fit_rows.append(dict(model=model,id=key,t=t,query=q,joint=opt,single=single,edits=changes,boundary=bool(boundary)))
                if boundary:
                    c['unresolved']+=1
                    continue
                d=all(x in (0,1) for x in single)
                c['N']+=1
                c['D']+=d
                c['K']+=d and (opt is None or opt>1)
                c['joint_infeasible']+=opt is None
                c['singleton_infeasible']+=None in single
                c['joint_feasible_singleton_infeasible']+=opt is not None and None in single
                c['joint_infeasible_in_D']+=opt is None and d
        for t,c in sorted(counters.items()):
            fit_metrics.append(dict(model=model,mapping='independent clean 1000 logits fit common545',tau=TAUS[t],
                       **rate_fields(c['N'],c['D'],c['K']),**{o:c[o] for o in ('unresolved','joint_infeasible','singleton_infeasible',
                           'joint_feasible_singleton_infeasible','joint_infeasible_in_D')},
                       allocated=len(ids),finite_D=c['D']-c['joint_infeasible_in_D'],finite_K=c['K']-c['joint_infeasible_in_D']))
        print('Independent fit and M5',model,'completed',flush=True)

    rng=np.random.default_rng(20261227)
    for model in ('vit','siglip','oidv2'):
        for delta in (0,1):
            rset=[r for r in m5_rows if (r['model'],r['delta'])==(model,delta)]
            for method in ('exact','lowest','violation','random'):
                mean_count=[]
                diffs=[]
                masks=Counter()
                cells=[]
                for r in rset:
                    p=r['results']
                    values=p['random'] if method=='random' else [p[method]]
                    feasible=[v for v in values if v['status']=='feasible']
                    if feasible and p['exact']['status']=='feasible':
                        x=float(np.mean([len(v['removed']) for v in feasible]))
                        mean_count.append(x)
                        diffs.append(x-len(p['exact']['removed']))
                    known={int(k):v for k,v in r['labels'].items() if v in (0,1)}
                    common=set(known)
                    for tag in ('exact','lowest','violation'):
                        v=p[tag]
                        if v['status']!='feasible':
                            common.clear()
                            break
                        common.difference_update(v['removed'])
                    masks['common_deterministic']+=len(common)
                    allrandom=common.copy()
                    for v in p['random']:
                        if v['status']!='feasible':
                            allrandom.clear()
                            break
                        allrandom.difference_update(v['removed'])
                    masks['common_all_random']+=len(allrandom)
                    if method!='random' and p[method]['status']=='feasible':
                        visible=sorted(set(r['query'])-set(p[method]['removed']))
                        z=dict(zip(visible,p[method]['displayed'],strict=True))
                        cells.extend((mid,known[mid],z[mid]) for mid in common)
                differences=np.array(diffs)
                ci=np.quantile([differences[rng.integers(0,len(differences),len(differences))].mean()
                         for _ in range(2000)],[.025,.975]).tolist() if diffs else None
                f1,ap=classification([(z,s) for _,z,s in cells])
                by=defaultdict(list)
                for mid,z,s in cells:
                    by[mid].append((z,s))
                paps=[ap for v in by.values() if (ap:=classification(v)[1]) is not None]
                table.append(dict(model=model,retained_delta=delta,method=method,eligible_images=len(rset),
                 comparable_feasible_images=len(diffs),mean_withdrawn=float(np.mean(mean_count)) if diffs else None,
                 delta_vs_exact=float(differences.mean()) if diffs else None,interval=ci,common_deterministic=masks['common_deterministic'],
                 common_all_random=masks['common_all_random'],micro_f1=f1,micro_ap=classification([(z,s) for _,z,s in cells])[1],
                 evaluable_map_mids=len(paps),mapped_AP=float(np.mean(paps)) if paps else None))

    write_rows(out/'m5-common.raw.jsonl.gz',m5_rows)
    write_rows(out/'repair-common.raw.jsonl.gz',repair_rows)
    write_rows(out/'independent-fit.raw.jsonl.gz',fit_rows)
    write_csv(out/'m5-common.csv',table)
    write_csv(out/'independent-fit-cells.csv',fit_metrics)
    dump(out/'m5-fit-summary.json',dict(freeze=ref,independent_fit=fits,withdrawal_contract_cases=len(m5_rows),
         feasibility_witnesses=m5_raw_stats['verified_witness'],repair_cases=len(repair_rows),independent_fit_cells=len(fit_metrics),
         raw_sha256={n:digest(out/f'{n}.raw.jsonl.gz') for n in ('m5-common','repair-common','independent-fit')},
         elapsed_seconds=perf_counter()-begun))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out','published'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    args=p.parse_args()
    run(args.assets,args.out,args.published,args.freeze)
