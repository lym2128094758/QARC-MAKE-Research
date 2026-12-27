"""Replay locked real scores with independent graph feasibility and certificate code."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
import json
from zipfile import ZipFile

import numpy as np

from io11 import EPS,SCALE,TAU,T,SEED,bound,csv_out,digest,dump,e,interval,read,rows,seeded,table
from models import arrays,audio_scores,coco_scores,common_scores,graph_oid,grid
from oracle import Dag
from rebuild import l0_outcome,paired


def require(condition,problem,where,out):
    if not condition:
        target=out/'first-discrepancy.json'
        if not target.exists():
            dump(target,dict(problem=problem,example=where))
        raise ValueError(f'{problem}; see {target}')


def independent_l0(dag,score,r,tau,out,field):
    q=r.get('q',r.get('query'))
    opt,sets=dag.enum(score,q,tau)
    require(opt==r[field] and (not sets or tuple(sorted(r['edits'])) in sets),
            'direct-edge release optimum or edit witness disagrees',dict(record=r,oracle=opt,sets=sets),out)
    singles=[dag.enum(score,[v],tau)[0] for v in q]
    require(singles==r['single'],'singleton direct-edge optimum disagrees',dict(record=r,oracle=singles),out)
    anti=not any((a,b) in dag.distance or (b,a) in dag.distance for a,b in combinations(q,2))
    require(anti==r.get('anti',r.get('antichain')),'antichain structural flag differs',r,out)
    return sets


def extract_common(pub):
    data={}
    for block in read(pub/'visual-run-index.json')['runs']:
        if block['dataset']!='common':
            continue
        model=block['model']
        selected=defaultdict(list)
        for r in rows(bound(pub/block['raw'],block['raw_sha256'])):
            if r['f'] not in ('top','fixed_vit') or r['k']!=4:
                continue
            selected[r['f'],r['t']].append(r)
        data[model]=selected
    return data


def diagnose_common(repo,assets,out,ids,axis,links,model_scores,fixed,params):
    pub=e(repo,'010')
    data=extract_common(pub)
    dag=Dag(axis,links)
    id_to_pos={key:i for i,key in enumerate(ids)}
    gates=Counter()
    phases=[]
    hardest=[]
    joint_sets={}
    matrix_rows=[]
    denominator_outputs=[]
    rounding=[]
    for model,entry in model_scores.items():
        source=entry['grid']
        other=entry['reconstructed_grid']
        changed=np.flatnonzero(np.any(source!=other,axis=1))
        comparisons=0
        for i in changed:
            fixed_q=np.lexsort((np.arange(len(axis)),-fixed[i]))[:4].tolist()
            old_q=np.lexsort((np.arange(len(axis)),-source[i]))[:4].tolist()
            new_q=np.lexsort((np.arange(len(axis)),-other[i]))[:4].tolist()
            require(old_q==new_q,'half-lattice perturbation changed own-query rank',
                    dict(model=model,id=ids[i],before=old_q,after=new_q),out)
            for tau in TAU:
                for q in (fixed_q,old_q):
                    before=dag.enum(source[i],q,tau)
                    after=dag.enum(other[i],q,tau)
                    ss=[(dag.enum(source[i],[v],tau)[0],dag.enum(other[i],[v],tau)[0]) for v in q]
                    require(before==after and all(a==b for a,b in ss),'half-lattice perturbation changed outcomes',
                        dict(model=model,id=ids[i],before=before,after=after,singletons=ss),out)
                    comparisons+=1
        rounding.append(dict(model=model,affected_images=len(changed),affected_values=int(np.count_nonzero(source!=other)),
                             max_absolute_grid_delta=int(np.max(np.abs(source-other),initial=0)),
                             paired_l0_outcomes_checked=comparisons))
        maximum,path_matrix=dag.background_gaps(source)
        direct_gap=source[:,dag.child]-source[:,dag.parent]-EPS
        direct_max=np.maximum(0,direct_gap.max(axis=1))
        for t,tau in enumerate(TAU):
            # With >=3 anchors, a violating background path always leaves its two
            # endpoints boxed for at least one singleton. The converse follows by release.
            mask=maximum<=2*tau
            path_only=(maximum>2*tau)&(direct_max<=2*tau)
            mapped=[]
            for family in ('top','fixed_vit'):
                branch=data[model][family,t]
                require({r['id'] for r in branch}==set(ids),'common graph branch rows missing',dict(model=model,t=t),out)
                by={r['id']:r for r in branch}
                raw_q=source if family=='top' else fixed
                queries=np.lexsort((np.broadcast_to(np.arange(len(axis)),raw_q.shape),-raw_q),axis=1)[:,:4]
                confirmed_d=[]
                for i,key in enumerate(ids):
                    r=by[key]
                    outcome,d,k=l0_outcome(r,'joint')
                    if outcome!='evaluated':
                        continue
                    require(r['q']==queries[i].tolist(),'stored query differs on reconstructed common scores',
                            dict(a=r,query=queries[i].tolist()),out)
                    require(d==bool(mask[i]),'k>=3 background-feasibility equivalence contradicted',r,out)
                    confirmed_d.append(d)
                    if t==1:
                        matrix_rows.append(dict(model=model,query=family,id=key,eligible=d,event=k))
                mapped.append(int(sum(confirmed_d)))
                phases.append(dict(model=model,tau=T[t],query=family,rows=len(confirmed_d),independently_D=mapped[-1]))
                if t!=1:
                    continue
                strata=defaultdict(list)
                for r in branch:
                    _,d,k=l0_outcome(r,'joint')
                    category='positive' if k else ('eligible_negative' if d else
                              ('joint_infeasible' if r['joint'] is None else 'joint_finite_singleton_infeasible'))
                    strata[category].append(r)
                for state,records in strata.items():
                    chosen=records if state=='positive' else sorted(records,key=lambda r:seeded(model,family,state,r['id']))[:12]
                    for r in chosen:
                        sets=independent_l0(dag,source[id_to_pos[r['id']]],r,tau,out,'joint')
                        gates[model,family,state]+=1
                        if state=='positive':
                            joint_sets[model,family,r['id']]=len(sets)
            require(mapped[0]==mapped[1],'fixed and own denominator unexpectedly differ',dict(model=model,t=t),out)
            denominator_outputs.append(dict(model=model,tau=T[t],N=len(ids),D=int(mask.sum()),
              excluded=int((~mask).sum()),exclusion_direct_paths=int((direct_max>2*tau).sum()),
              exclusion_only_multihop=int(path_only.sum()),
              median_background_min_radius=float(np.median(maximum)/SCALE/2),
              p90_background_min_radius=float(np.quantile(maximum,.9)/SCALE/2),
              median_direct_edge_violations=int(np.median((direct_gap>0).sum(axis=1))),
              median_scores_std=float(np.median(entry['scores'].std(axis=1))),
              raw_scores_affine_from_cosine=entry['affine']))
        candidates=np.flatnonzero(maximum>2*TAU[1])
        groups=defaultdict(list)
        for i in candidates:
            j=int(path_matrix[i].argmax())
            groups[int(dag.path_left[j]),int(dag.path_right[j])].append(i)
        for (a,b),cohort in sorted(groups.items(),key=lambda row:(-len(row[1]),row[0]))[:15]:
            j=max(cohort,key=lambda j:maximum[j])
            hardest.append(dict(model=model,parent=axis[a],child=axis[b],path=[axis[v] for v in dag.paths[a,b]],
                images=len(cohort),representative=ids[j],representative_min_radius=float(maximum[j]/SCALE/2),
                parent_score=float(source[j,a]/SCALE),child_score=float(source[j,b]/SCALE)))
    merged={(r['model'],r['query'],r['id']):(r['eligible'],r['event']) for r in matrix_rows}
    models=('vit','siglip','oidv2')
    comparisons=[('between_models',(a,'fixed_vit'),(b,'fixed_vit')) for a,b in combinations(models,2)]
    comparisons.extend(('own_vs_fixed',(m,'fixed_vit'),(m,'top')) for m in models)
    groups=[]
    for contrast,first,second in comparisons:
        both=[key for key in ids if merged[*first,key][0] and merged[*second,key][0]]
        left=[int(merged[*first,key][1]) for key in both]
        right=[int(merged[*second,key][1]) for key in both]
        delta,ci=paired([b-a for a,b in zip(left,right,strict=True)],20261228)
        groups.append(dict(contrast=contrast,left_model=first[0],right_model=second[0],left_query=first[1],right_query=second[1],
            tau=T[1],common_D=len(both),left_K=sum(left),right_K=sum(right),paired_delta=delta,CI=ci,
            both_events=sum(a and b for a,b in zip(left,right,strict=True))))
    all_d=[key for key in ids if all(merged[m,'fixed_vit',key][0] for m in model_scores)]
    triple={m:sum(merged[m,'fixed_vit',k][1] for k in all_d) for m in model_scores}
    overlap=Counter()
    for key in ids:
        active=','.join(m for m in model_scores if merged[m,'fixed_vit',key][0])
        overlap[active or 'none']+=1
    check_families=defaultdict(Counter)
    for block in read(pub/'visual-run-index.json')['runs']:
        if block['dataset']!='common':
            continue
        model=block['model']
        g=model_scores[model]['grid']
        maximum=dag.background_gaps(g)[0]
        for r in rows(bound(pub/block['raw'],block['raw_sha256'])):
            status,d,k=l0_outcome(r,'joint')
            if status!='evaluated':
                continue
            if len(r['q'])<3:
                check_families[model,r['f'],r['k']]['under_three']+=1
                if d and maximum[id_to_pos[r['id']]]>2*TAU[r['t']]:
                    check_families[model,r['f'],r['k']]['D_beyond_all_background']+=1
                continue
            require(d==bool(maximum[id_to_pos[r['id']]]<=2*TAU[r['t']]),
                    'query family or short threshold equivalence',dict(model=model,record=r),out)
            check_families[model,r['f'],r['k']]['checked_ge3']+=1
    result=dict(folds=params,independent_reduction_grid_check=rounding,all_image_denominators=phases,background_summary=denominator_outputs,
                most_frequent_witness_paths=hardest,paired_intersections=groups,triple_intersection=dict(N=len(all_d),K=triple),
                joint_support_patterns=dict(overlap),query_family_diagnosis=[dict(model=k[0],family=k[1],k=k[2],**v)
                    for k,v in sorted(check_families.items())],
                l0_independent_strata=[dict(model=k[0],query=k[1],stratum=k[2],checked=v) for k,v in sorted(gates.items())],
                positive_optimal_set_count_distribution=dict(Counter(joint_sets.values())),
                model_difference_limit='cohort, graph and fixed queries held constant; model-specific score surfaces, not a randomized causal architecture comparison')
    dump(out/'denominator-diagnosis.json',result)
    csv_out(out/'paired-common.csv',groups)
    csv_out(out/'worst-paths.csv',hardest)
    print('Common graph D and independent L0',sum(gates.values()),'including positive',
          sum(n for (m,f,k),n in gates.items() if k=='positive'),flush=True)


def verify_audio(repo,assets,out):
    pub=e(repo,'010')
    ids,axis,edges,values,group=audio_scores(repo,assets)
    dag=Dag(axis,edges)
    index={v:i for i,v in enumerate(ids)}
    active={r['id']:r for r in group['eval']}
    scope={'dev':group['fit'],'eval':group['eval']}
    verify=Counter()
    all_items=scope['dev']+scope['eval']
    for field in ('id','group','uploader','sha256','pcm_sha256'):
        require(len({r[field] for r in all_items})==len(all_items),'admitted cohort overlap',dict(field=field),out)
    official=assets/'QARC-NEXT-004/external'
    receipt=read(e(repo,'009')/'fsd-metadata-audit.json')['release_sha256']
    by={r['id']:r for r in read(bound(official/'ontology-pinned',receipt['ontology-pinned']))}
    term_counts=Counter()
    import csv
    with ZipFile(bound(official/'metadata',receipt['metadata'])) as f:
        for split,cohort in scope.items():
            items=json.loads(f.read(f'FSD50K.metadata/{split}_clips_info_FSD50K.json'))
            labels={r['fname']:set(r['mids'].split(',')) for r in csv.DictReader(f.read(
                f'FSD50K.metadata/collection/collection_{split}.csv').decode().splitlines())}
            for row in cohort:
                record=items[row['id']]
                group_hash=sha256(record['uploader'].strip().casefold().encode()).hexdigest()
                require(group_hash==row['uploader'] and record['license']==row['license'] and '/publicdomain/zero/' in row['license'],
                        'unlicensed or matching uploader inconsistent',dict(id=row['id']),out)
                require(set(row['mids'])==labels[row['id']]&set(axis),'direct annotation set mismatch',dict(id=row['id']),out)
                verify[split+'_provenance']+=1
    for a,b in edges:
        require(b in by[a]['child_ids'],'new undocumented audio edge',dict(parent=a,child=b),out)
    statuses=Counter()
    positive=[]
    seen=set()
    for r in rows(bound(pub/'audio-l0.raw.jsonl.gz',read(pub/'audio-score-summary.json')['raw_sha256']['audio-l0'])):
        if r['f']!='top' or r['k']!=4:
            continue
        require((r['id'],r['t']) not in seen and active[r['id']]['group']==r['group'],'audio row identity mismatch',r,out)
        seen.add((r['id'],r['t']))
        score=values[index[r['id']]]
        q=np.lexsort((np.arange(len(axis)),-score))[:4].tolist()
        require(q==r['q'],'audio saved query rank differs',dict(expected=q,row=r),out)
        sets=independent_l0(dag,score,r,TAU[r['t']],out,'l0')
        _,d,k=l0_outcome(r,'l0')
        statuses['evaluated']+=1
        statuses['D']+=d
        if k:
            terms=[]
            for a,b in zip(dag.path_left,dag.path_right,strict=True):
                edge=(int(a),int(b))
                gap=int(score[b]-score[a]-dag.distance[edge])
                qcount=int(a in q)+int(b in q)
                if gap>(2-qcount)*TAU[r['t']] and qcount:
                    path=dag.paths[edge]
                    pending=[(axis[x],axis[y]) for x,y in zip(path,path[1:])]
                    term_counts.update(pending)
                    terms.append(dict(path=[dict(mid=axis[v],label=by[axis[v]]['name']) for v in path],
                        endpoint_roles=['query' if v in q else 'background' for v in (a,b)],
                        formal_path_gap=gap/SCALE,threshold=(2-qcount)*TAU[r['t']]/SCALE,
                        edge_defs=[dict(parent=x,child=y,parent_name=by[x]['name'],child_name=by[y]['name'],
                                  parent_definition_hash=sha256(by[x]['description'].encode()).hexdigest(),
                                  child_definition_hash=sha256(by[y]['description'].encode()).hexdigest()) for x,y in pending]))
            positive.append(dict(id=r['id'],group=r['group'],tau=T[r['t']],q=[axis[x] for x in q],
                                 optimum=r['l0'],all_optimum_sets=[[axis[j] for j in x] for x in sets],
                                 singleton=r['single'],direct_positive_mids=active[r['id']]['mids'],
                                 positive_query_mids=sorted(set(active[r['id']]['mids'])&{axis[x] for x in q}),
                                 active_paths=terms))
    unique={(r['group'],tuple(sorted(r['q']))) for r in positive}
    require(len(seen)==657 and len(unique)==7,'audio positive bundle count differs',dict(seen=len(seen),positive=positive),out)
    dump(out/'audio-positive-audit.json',dict(provenance=dict(verify),status=dict(statuses),events=positive,
        unique_positive_bundles=len(unique),edges_from_active_paths=[dict(parent=a,child=b,paths=n) for (a,b),n in term_counts.items()],
        limitation='distinct Freesound collection and admitted groups; AudioSet training content overlap unknown'))
    print('Audio',len(seen),'exact primary rows, events',len(positive),'unique',len(unique),flush=True)
    return ids,axis,edges,values


def certificate_audit(repo,assets,out,common,audio):
    pub=e(repo,'010')
    files=[(x['file'],x['sha256']) for x in read(pub/'l1-run-index.json')]
    files.append(('audio-l1.raw.jsonl.gz',read(pub/'audio-score-summary.json')['raw_sha256']['audio-l1']))
    ids,axis,links,visual,_,_=common
    families=[]
    for file,h in files:
        if file.startswith('audio'):
            keys,axis_source,es,g=audio
            ds,model='audio','ast'
        else:
            _,ds,model=file.removesuffix('.raw.jsonl.gz').split('-')
            if ds=='common':
                keys,axis_source,es,g=ids,axis,links,visual[model]['grid']
            else:
                keys,axis_source,es,g=coco_scores(repo,assets,model)
        ix={k:i for i,k in enumerate(keys)}
        graph=Dag(axis_source,es)
        metrics=Counter()
        minimum=None
        largest_diff=0.
        for r in rows(bound(pub/file,h)):
            s=g[ix[r['id']]]
            q=r.get('q',r.get('query'))
            sol=r.get('joint',r.get('solution'))
            tau=TAU[r['t']]
            try:
                obj=graph.certificate(s,q,tau,sol)
                for v,single in zip(q,r['single'],strict=True):
                    if graph.cost1(s,v,tau)!=single:
                        raise ValueError('exact independent singleton L1 mismatch')
                if obj:
                    metrics['verified_interval']+=1
                    metrics['max_raw_stationarity'] = max(metrics['max_raw_stationarity'],obj['raw_stationarity'])
                    metrics['max_primal_residual'] = max(metrics['max_primal_residual'],obj['primal_residual'])
                    metrics['max_dual_gap'] = max(metrics['max_dual_gap'],obj['upper']-obj['lower'])
                    metrics['endpoint_corrected_certificates']+=obj['nontrivial_endpoint_correction']
                    minimum=obj['lower'] if minimum is None else min(minimum,obj['lower'])
                else:
                    metrics[sol['status']]+=1
                if ds=='audio' or 'full_graph_seconds' in r:
                    val,res=graph.lp(s,q,tau)
                    if val is None:
                        if sol['status']!='infeasible':
                            raise ValueError('independent complete LP disagrees with finite certificate')
                    elif obj is None or not obj['lower']/SCALE-1e-8 <=val<=obj['upper']/SCALE+1e-8 or res>1e-8:
                        raise ValueError('independent complete LP objective lies outside valid interval')
                    if val is not None:
                        largest_diff=max(largest_diff,abs(val-obj['upper']/SCALE))
                    metrics['whole_graph_LP']+=1
                metrics['recorded']+=1
                metrics['singleton_L1']+=len(q)
            except (ValueError,ArithmeticError,KeyError) as failure:
                require(False,str(failure),dict(file=file,row=r),out)
        families.append(dict(dataset=ds,model=model,counts=dict(metrics),minimum_lower=minimum,
                             positive_max_LP_discrepancy=largest_diff,unit_lattice=SCALE))
        print('L1 certificates',ds,model,dict(metrics),flush=True)
    dump(out/'l1-certificate-audit.json',families)


def special_anti(repo,assets,out):
    pub=e(repo,'010')
    raw=read(pub/'anti4-summary.json')
    selected=[r for r in rows(bound(pub/'anti4.raw.jsonl.gz',raw['archive_sha256']))
              if r['joint'] is not None and None in r['single']]
    require(len(selected)==219,'not exactly 219 joint-finite singleton-infinite cases',dict(found=len(selected)),out)
    axis,edges=graph_oid(repo,assets,False)
    dag=Dag(axis,edges)
    base=assets/'public-rebuild-v1/predictions/vit-full/scores.npz'
    old=arrays(bound(base,read(e(repo,'003')/'full-inputs.json')['inputs']['predictions/vit-full/scores.npz']))
    lookup={k:i for i,k in enumerate(old['ids'].tolist())}
    matrix=grid(old['scores'].astype(float))
    if old['mids'].tolist()!=axis:
        raise ValueError('anti4 archived labels are in an unknown order')
    report=[]
    for r in selected:
        s=matrix[lookup[r['id']]]
        q=r['q']
        t=TAU[r['t']]
        joint,res=dag.lp(s,q,t)
        singles=[dag.lp(s,[v],t)[0] for v in q]
        require(joint is not None and abs(joint-r['joint'])<=1e-8 and
                all((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-8)
                    for a,b in zip(singles,r['single'],strict=True)) and res<=1e-8,
                'anti4 special-case LP discrepancy',dict(row=r,actual_joint=joint,actual_single=singles),out)
        report.append(dict(id=r['id'],tau=T[r['t']],q=[axis[v] for v in q],joint=joint,single=singles,
                          joint_abs_error=abs(joint-r['joint']),residual=res))
    dump(out/'anti4-special-audit.json',dict(verified=len(report),LP_solves=5*len(report),rows=report))
    print('anti4 full independent special LP checks',len(report),flush=True)


def verify_m5(repo,out,common):
    pub=e(repo,'010')
    ids,axis,links,visual,_,_=common
    index={v:i for i,v in enumerate(ids)}
    g=Dag(axis,links)
    c=Counter()
    for r in rows(bound(pub/'m5-common.raw.jsonl.gz',read(pub/'m5-fit-summary.json')['raw_sha256']['m5-common'])):
        s=visual[r['model']]['grid'][index[r['id']]]
        q,tau=r['query'],TAU[1]
        p=r['results']
        check=None
        for k in range(len(q)+1):
            qualifying=False
            for remove in combinations(q,k):
                remaining=sorted(set(q)-set(remove))
                val,_=g.enum(s,remaining,tau)
                if val is not None and val<=r['delta']:
                    qualifying=True
                    break
            if qualifying:
                check=k
                break
        require(check==r['minimum_exact'],'M5 minimum withdrawal not reproduced',r,out)
        for key in ('exact','lowest','violation','random'):
            states=p[key] if key=='random' else [p[key]]
            for sol in states:
                if sol['status']!='feasible':
                    c['policy_infeasible']+=1
                    continue
                g.check_display(s,q,tau,sol)
                require(len(sol['edits'])<=r['delta'] and len(sol['removed'])>=check,'wrong retained edit or removal count',r,out)
                c['verified_policy_witness']+=1
        c['checked_contracts']+=1
    for r in rows(bound(pub/'repair-common.raw.jsonl.gz',read(pub/'m5-fit-summary.json')['raw_sha256']['repair-common'])):
        s=visual[r['model']]['grid'][index[r['id']]]
        for key in ('greedy','confidence','projection'):
            sol=r[key]
            require(not sol.get('removed'),'repair baseline silently changed its action domain',dict(row=r,method=key),out)
            g.check_display(s,r['q'],TAU[1],sol)
            c['baseline_primal_witness']+=1
        g.certificate(s,r['q'],TAU[1],r['projection'])
        c['projection_duals']+=1
    dump(out/'m5-witness-audit.json',dict(c))
    print('M5 exact and all policy witnesses',dict(c),flush=True)


def main(repo,assets,out,stage):
    started=perf_counter()
    common=common_scores(repo,assets) if stage in ('diagnose','certificates','m5','all') else None
    if stage in ('diagnose','all'):
        diagnose_common(repo,assets,out,*common)
    if stage in ('audio','all','certificates'):
        au=verify_audio(repo,assets,out) if stage in ('audio','all') else audio_scores(repo,assets)[:4]
    if stage in ('certificates','all'):
        certificate_audit(repo,assets,out,common,au)
    if stage in ('anti4','all'):
        special_anti(repo,assets,out)
    if stage in ('m5','all'):
        verify_m5(repo,out,common)
    dump(out/f'runtime-{stage}.json',dict(stage=stage,wall_seconds=perf_counter()-started,seed=SEED))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=('diagnose','audio','certificates','m5','anti4','all'),default='all')
    a=p.parse_args()
    main(a.repo,a.assets,a.out,a.stage)
