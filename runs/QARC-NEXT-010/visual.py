"""Run the frozen real-image matrix, preserving batches and exact comparison semantics."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import expit

from common import HERE,RUNS,TAUS,bound,checked,digest,dump,evidence,freeze_check,gz_rows,load,oi_taxonomy,read_csv,write_csv
from diagnose import EPS,SCALE,TAUS as GRID_TAU,Scores,query_sets
from reanalyse import EdgeBoxes
from repair import project
from solve import ExternalGraph
from verify_saved import certified_projection
from coverage import rate_fields

MODELS=('vit','rn50','siglip','oidv2')
TASK_PREFIX='QARC-NEXT-010'


def datasheet(path,n=None):
    with np.load(path,allow_pickle=False) as f:
        record={k:f[k] for k in ('ids','mids','cos','logits','scores','fold_assignment') if k in f}
    if ((n is not None and len(record['ids'])!=n) or len(set(record['mids'].tolist()))!=len(record['mids'])
         or len(set(record['ids'].tolist()))!=len(record['ids'])):
        raise ValueError('unexpected score axes')
    return record


def align(record,ids,mids,array):
    ix=[{key:i for i,key in enumerate(record[name].tolist())} for name in ('ids','mids')]
    result=record[array][np.ix_([ix[0][v] for v in ids],[ix[1][v] for v in mids])]
    if not np.isfinite(result).all():
        raise ValueError('nonfinite input score')
    return result


def common_fit(raw,folds):
    import math
    records=[]
    scores=np.empty(raw.shape,np.float64)
    for fold in range(5):
        held=(folds==fold)
        pool=raw[~held].astype(np.float64).ravel()
        mu,sigma=float(pool.mean()),float(pool.std(ddof=0))
        ref_mu=math.fsum(pool)/len(pool)
        ref_sigma=(math.fsum((v-ref_mu)**2 for v in pool)/len(pool))**.5
        if not sigma>0 or max(abs(mu-ref_mu),abs(sigma-ref_sigma))>1e-12:
            raise ValueError('clean-fold independent reconstruction failed')
        scores[held]=expit((raw[held].astype(float)-mu)/sigma)
        ref=expit((raw[held].astype(float)-ref_mu)/ref_sigma)
        delta=float(np.abs(scores[held]-ref).max())
        if delta>1e-12:
            raise ValueError('fold scores independently reconstructed incorrectly')
        records.append(dict(fold=fold,mu=mu,sigma=sigma,eval_images=int(held.sum()),fit_images=int((~held).sum()),error=delta))
    return scores,records


def graph_data(mids,links):
    graph=ExternalGraph(dict(nodes=[dict(id=v) for v in mids],edges=[dict(parent=a,child=b) for a,b in links]))
    graph.desc,graph.anc=defaultdict(set),defaultdict(set)
    for a,b in zip(graph.p.tolist(),graph.c.tolist(),strict=True):
        graph.desc[a].add(b)
        graph.anc[b].add(a)
    return graph


def inputs(assets,local,dataset,model):
    if dataset=='coco':
        from score import locked_inputs
        p,desc,rows=locked_inputs()
        orig=load(evidence('007B')/'cohort-summary.json')
        mids=[r['id'] for r in desc['nodes']]
        links=[(e['parent'],e['child']) for e in desc['edges']]
        ids=[r['id'] for r in rows if r['role']=='analysis']
        records={}
        paths={}
        for role in ('analysis','fit'):
            if model=='siglip':
                root=local/f'coco-siglip-{role}'
                receipt=load(root/'summary.json')
            else:
                root=assets/f'QARC-NEXT-007B/{model}-{role}'
                receipt=load(evidence('007B')/f'{model}-{role}-inference.json')
            paths[role]=receipt['scores_sha256']
            records[role]=datasheet(checked(root/'scores.npz',paths[role]),p['counts'][role])
            if records[role]['ids'].tolist()!=[r['id'] for r in rows if r['role']==role]:
                raise ValueError('COCO split axis mismatch')
        fit=records['fit']['cos'].astype(float)
        params=load((local/'coco-siglip-fit/parameters.json') if model=='siglip'
                    else evidence('007B')/f'{model}-fit-parameters.json')
        mu,sd=params['center'],params['scale']
        if max(abs(fit.mean()-mu),abs(fit.std()-sd))>1e-12:
            raise ValueError('COCO frozen fit reconstruction mismatch')
        s=expit((align(records['analysis'],ids,mids,'cos').astype(float)-mu)/sd)
        return ids,graph_data(mids,links),s,None,dict(sources=paths,fit=1000,fit_mu=mu,fit_sd=sd,cohort=p['cohort_sha256'])
    mids,links=oi_taxonomy(assets)
    base=assets/'public-rebuild-v1'
    vitpath=base/'predictions/vit-full/scores.npz'
    vitsha=load(evidence('002')/'verification.json')['local_artifacts']['predictions/vit-full/scores.npz']['sha256']
    vit=datasheet(checked(vitpath,vitsha),3000)
    path=assets/'QARC-NEXT-003/siglip-full/scores.npz'
    sigsha=load(evidence('003')/'siglip-full-summary.json')['npz_sha256']
    # Load only the chosen model; retain first-party ViT as the common ranking anchor.
    if model=='oidv2':
        directory=local/'resnet-old'
        modelsha=load(directory/'summary.json')['sha256']
        source=datasheet(checked(directory/'scores.npz',modelsha),3000)
    elif model=='siglip':
        modelsha=sigsha
        source=datasheet(checked(path,sigsha),3000)
    else:
        modelsha=vitsha
        source=vit
    ids=vit['ids'].tolist()
    folds=vit['fold_assignment']
    if not np.array_equal(np.bincount(folds),np.full(5,600)):
        raise ValueError('old fold map changed')
    if 'fold_assignment' in source and not np.array_equal(source['fold_assignment'],folds):
        raise ValueError('model fold map differs')
    if dataset=='old601':
        s=align(source,ids,mids,'scores').astype(float)
        return ids,graph_data(mids,links),s,None,dict(sources={'analysis':modelsha},folds=folds.tolist(),archived_mapping=True)
    scoped=set(mids)
    scoped.difference_update(load(evidence('009')/'supervised-assets.json')['missing_mids'])
    nodes=sorted(scoped)
    links=[(a,b) for a,b in links if a in scoped and b in scoped]
    if (len(nodes),len(links))!=(545,491):
        raise ValueError('invalid common axis')
    raw=align(source,ids,nodes,'logits')
    scores,calibration=common_fit(raw,folds)
    fixed=align(vit,ids,nodes,'cos')
    label_file=base/'labels.npz'
    with np.load(checked(label_file,load(evidence('002')/'verification.json')['local_artifacts']['labels.npz']['sha256']),allow_pickle=False) as f:
        label_record={k:f[k] for k in ('ids','mids','labels')}
    known=align(label_record,ids,nodes,'labels')
    coverage=Counter(known.ravel().tolist())
    return ids,graph_data(nodes,links),scores,fixed,dict(
        sources={'analysis':modelsha,'fixed_vit':vitsha},folds=dict(zip(ids,folds.tolist(),strict=True)),
        calibration=calibration,annotation=coverage,induced_missing_reachability_pairs=7)


def cells(dataset,model):
    prior=tuple(read_csv(evidence('009')/'coverage.csv'))
    lookup='oidv2_resnet101' if model=='oidv2' else model
    filtered=[]
    for r in prior:
        # NEXT-009 transposed model and mapping when writing its missing rows.
        if r['status']!='missing' or r['mapping']!=lookup:
            continue
        if ((dataset=='coco' and r['dataset']=='COCO-Stuff')
            or (dataset=='old601' and r['dataset']=='Open Images old' and model=='siglip')
            or (dataset=='common' and model=='oidv2')):
            cls=r['query_family']
            k=0 if cls=='threshold' else int(r['k'])
            filtered.append((cls,k,TAUS.index(r['tau']),'candidate113'))
    if dataset=='common':
        if model!='oidv2':
            filtered.extend(('top',4,t,'common_own_extra') for t in range(3))
        filtered.extend(('fixed_vit',4,t,'common_fixed') for t in range(3))
    return sorted(filtered)


def raw_enum(score,query,tau,graph,layers):
    from itertools import combinations
    for n in range(len(query)+1):
        edits=list(combinations(query,n))
        own=set(query)
        lo=np.broadcast_to(np.maximum(0,score-tau),(len(edits),graph.n)).copy()
        hi=np.broadcast_to(np.minimum(SCALE,score+tau),(len(edits),graph.n)).copy()
        for i,row in enumerate(edits):
            if row:
                lo[i,list(row)],hi[i,list(row)] = 0,SCALE
            fixed=list(own-set(row))
            lo[i,fixed]=hi[i,fixed]=score[fixed]
        for a,b in layers:
            np.minimum.at(hi,(slice(None),b),hi[:,a]+EPS)
        valid=np.all(hi>=lo,axis=1)
        if np.any(valid):
            group=[tuple(sorted(edit)) for i,edit in enumerate(edits) if valid[i]]
            z=hi[np.flatnonzero(valid)[0]]
            if np.any(z[graph.ec]-z[graph.ep]>EPS):
                raise ValueError('bad independent full edge witness')
            return n,group
    return None,[]


def compute(dataset,model,assets,local,ref):
    begin=perf_counter()
    bound('visual-freeze.json',ref)
    freeze_check()
    design=cells(dataset,model)
    if not design:
        raise ValueError('requested lane has no new cells')
    ids,graph,cal,fixed,meta=inputs(assets,local,dataset,model)
    stamp=dict(freeze=ref,inputs=meta['sources'],scoped_design=design,cohort_count=len(ids),primary_ids=ids[:100])
    runs=local/f'{dataset}-{model}-matrix'
    runs.mkdir(exist_ok=True)
    score=np.rint(np.ldexp(cal,40)).astype(np.int64)*25
    if dataset=='old601' and not np.array_equal(score/SCALE,cal):
        raise ValueError('stored fivefold scores did not reconstruct exactly')
    independent=EdgeBoxes(graph.n,list(zip(graph.ep.tolist(),graph.ec.tolist(),strict=True)))
    batch_fingerprints=[]
    starts=[0,*range(100,len(ids),200)]
    for i in starts:
        path=runs/f'{i:04}.jsonl.gz'
        receipt=path.with_suffix('.json')
        end=min(i+(100 if i==0 else 200),len(ids))
        if receipt.exists():
            saved=load(receipt)
            checked(path,saved['sha256'])
            if saved['identity']!=json.loads(json.dumps(stamp)):
                raise ValueError('matrix checkpoint does not match protocol')
            batch_fingerprints.append(saved)
            continue
        cases=[]
        checks=Counter()
        for j in range(i,end):
            iid=ids[j]
            state=Scores(graph,score[j])
            queries={(f,k):q for f,k,q in query_sets(graph,score[j],iid)}
            if fixed is not None:
                queries['fixed_vit',4]=np.lexsort((graph.lex,-fixed[j]))[:4].tolist()
            gap=score[j,graph.c]-score[j,graph.p]-graph.d
            for f,k,t,lane in design:
                q=queries[f,k]
                status='evaluated' if q else ('empty' if f=='threshold' else 'unmatched')
                row=dict(id=iid,f=f,k=k,t=t,lane=lane,q=q,status=status)
                if q:
                    tau=GRID_TAU[t]
                    joint,edits=state.l0(q,tau)
                    singles=state.singletons(q,tau,False)
                    boundary=dataset!='old601' and any(np.any(np.abs(gap-x)<=25) for x in (0,tau,2*tau))
                    row.update(joint=joint,edits=edits,single=singles,boundary=bool(boundary),
                               anti=not any(b in graph.comparable[a] for a in q for b in q))
                    audit=(j<100 and k==4 and f in ('top','fixed_vit')) or (j<8 and f=='antichain') or (j%197==0)
                    if audit:
                        exact,sets=raw_enum(state.s,q,tau,graph,independent.layers)
                        if exact!=joint or (sets and tuple(edits) not in sets):
                            dump(runs/'failure.json',dict(row,oracle=exact,oracle_sets=sets))
                            raise ValueError('independent direct-edge optimum mismatch')
                        for v,single in zip(q,singles,strict=True):
                            check,_=raw_enum(state.s,[v],tau,graph,independent.layers)
                            if check!=single:
                                raise ValueError('single query independent mismatch')
                        checks['bundle_enum']+=1
                        checks['singleton_enum']+=len(q)
                    if j<8 and f in ('top','fixed_vit') and k==4:
                        solution=project(state,q,tau)
                        certified_projection(state,q,tau,solution)
                        val,residual=independent.lp(state.s,q,tau)
                        if ((val is None and solution['status']!='infeasible') or
                           (val is not None and ('lower' not in solution or
                            not solution['lower']/SCALE-1e-8<=val<=solution['upper']/SCALE+1e-8 or residual>1e-8))):
                            raise ValueError('full graph LP preflight mismatch')
                        checks['full_lp']+=1
                cases.append(row)
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as stream,gzip.GzipFile(fileobj=stream,filename='',mtime=0) as zipped:
            for case in cases:
                zipped.write((json.dumps(case,separators=(',',':'),allow_nan=False)+'\n').encode())
        tmp.replace(path)
        saved=dict(identity=stamp,sha256=digest(path),file=path.name,rows=len(cases),audit=checks)
        dump(receipt,saved)
        batch_fingerprints.append(saved)
        if i%1000==0 or end==len(ids):
            print(dataset,model,end,len(ids),len(design),'cells',flush=True)
    aggregates=defaultdict(Counter)
    unique=defaultdict(dict)
    for batch in batch_fingerprints:
        for r in gz_rows(checked(runs/batch['file'],batch['sha256'])):
            key=r['f'],r['k'],r['t'],r['lane']
            c=aggregates[key]
            c['allocated']+=1
            if r['status']!='evaluated':
                c[r['status']]+=1
                continue
            if r['boundary']:
                c['numerical_unresolved']+=1
                continue
            c['N']+=1
            jfail=r['joint'] is None
            sfail=any(s is None for s in r['single'])
            d=all(s in (0,1) for s in r['single'])
            k=d and (jfail or r['joint']>1)
            c['D']+=d
            c['K']+=k
            c['joint_infeasible']+=jfail
            c['singleton_infeasible']+=sfail
            c['joint_feasible_singleton_infeasible']+=not jfail and sfail
            c['joint_infeasible_in_D']+=jfail and d
            c['anti_K']+=k and r['anti']
            if r['f'] in ('top','fixed_vit') and r['k']==4:
                token=r['id'],tuple(sorted(r['q']))
                target=unique[r['f'],r['lane']]
                old=target.get(token,(False,False,r['anti']))
                target[token]=(old[0] or d,old[1] or k,old[2])
    columns=('allocated','empty','unmatched','numerical_unresolved','joint_infeasible','singleton_infeasible',
             'joint_feasible_singleton_infeasible','joint_infeasible_in_D','anti_K')
    summary=[]
    for (f,k,t,lane),c in sorted(aggregates.items()):
        rates=rate_fields(c['N'],c['D'],c['K'])
        row=dict(dataset=dataset,model=model,family=f,k=k,tau=TAUS[t],lane=lane,**rates)
        if c['N']+sum(c[key] for key in ('empty','unmatched','numerical_unresolved'))!=c['allocated']:
            raise ValueError('incomplete evaluated accounting')
        finite_d=c['D']-c['joint_infeasible_in_D']
        finite_k=c['K']-c['joint_infeasible_in_D']
        row.update({o:c[o] for o in columns},finite_D=finite_d,finite_K=finite_k)
        summary.append(row)
    if len(summary)!=len(design) or any(r['allocated']!=len(ids) for r in summary):
        raise ValueError('matrix did not cover every allocated cohort')
    topology=[]
    for (family,lane),book in unique.items():
        d,k,anti=(sum(val[i] for val in book.values()) for i in range(3))
        topology.append(dict(family=family,lane=lane,unique_bundles=len(book),unique_D=d,unique_K=k,
                            antichain_unique_K=sum(k and a for d,k,a in book.values())))
    dump(runs/'summary.json',dict(identity=stamp,calibration=meta,case_count=sum(r['allocated'] for r in summary),
          batches=batch_fingerprints,summary=summary,topology=topology,elapsed_seconds=perf_counter()-begin))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--lanes',nargs='+',required=True)
    args=p.parse_args()
    for lane in args.lanes:
        dataset,model=lane.split(':')
        compute(dataset,model,args.assets,args.out,args.freeze)
