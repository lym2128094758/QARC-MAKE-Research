"""Independent anti-4, L1 and hierarchy ablation on frozen real visual assets."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from common import TAUS,bound,checked,digest,dump,evidence,gz_rows,load,oi_taxonomy,write_csv
from audit_common import smoke_manifest
from coverage import rate_fields
from diagnose import EPS
from diagnose import SCALE,TAUS as BUDGETS,Scores,load as load_old
from reanalyse import EdgeBoxes,archived
from repair import project
from verify_saved import certified_projection
from visual import graph_data,inputs,raw_enum


def write_rows(path,rows):
    temp=path.with_suffix('.part')
    with temp.open('wb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',filename='',mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode())
    temp.replace(path)


def anti4(assets,local,ref):
    begin=perf_counter()
    graph,ids,mats,_,receipt=load_old(assets/'public-rebuild-v1')
    prior={key for key,_,_ in smoke_manifest(assets)}
    filtered=[row for row in archived(assets,'full','full-runtime.json') if
              row['model']=='vit' and row['id'] not in prior and row['family']=='antichain']
    if len(filtered)!=8700:
        raise ValueError('invalid historical anti4 support')
    boxes=EdgeBoxes(graph.n,list(zip(graph.ep.tolist(),graph.ec.tolist(),strict=True)))
    target=local/'anti4'
    target.mkdir(exist_ok=True)
    audit=Counter()
    timings=[]
    checks=[]
    for offset in range(0,len(filtered),300):
        path=target/f'{offset:05}.jsonl.gz'
        info=path.with_suffix('.json')
        if info.exists():
            previous=load(info)
            if previous['freeze']!=ref:
                raise ValueError('anti4 batch frozen under a different ref')
            checked(path,previous['sha256'])
            rows=list(gz_rows(path))
            if [(r['id'],r['t']) for r in rows]!=[(r['id'],r['t']) for r in filtered[offset:offset+300]]:
                raise ValueError('anti4 cache identity differs')
        else:
            rows=[]
            for r in filtered[offset:offset+300]:
                if not r['antichain'] or ids[r['i']]!=r['id']:
                    raise ValueError('wrong cached anti4 row')
                q,score,tau=r['q'],mats['vit'][r['i']],BUDGETS[r['t']]
                clip=boxes.coordinate_costs(score,q,tau)
                exact_single=[boxes.isolated_cost(score,[v],tau) for v in q]
                started=perf_counter()
                joint,res=boxes.lp(score,q,tau)
                single=[boxes.lp(score,[v],tau)[0] for v in q]
                diff=None if joint is None or clip is None else abs(joint-sum(clip)/SCALE)
                single_equal=all((a is None and b is None) or
                      (a is not None and b is not None and abs(a/SCALE-b)<=1e-8)
                      for a,b in zip(exact_single,single,strict=True))
                finite=joint is not None and all(v is not None for v in single)
                correct=((joint is None and clip is None) or (diff is not None and diff<=1e-8 and res<=1e-8)) and single_equal
                excess=joint>max(single)+1e-8 if finite else None
                pred=sum(x>0 for x in clip)>=2 if finite and clip is not None else None
                if finite:
                    correct=correct and pred==excess
                row=dict(id=r['id'],t=r['t'],q=q,joint=joint,single=single,clip=clip,exact_single=exact_single,
                         max_primal_residual=res,difference=diff,structural_positive=excess,passed=bool(correct),
                         lp_seconds=perf_counter()-started)
                if not correct:
                    dump(target/'failure.json',row)
                    raise ValueError('anti4 mismatch')
                rows.append(row)
            write_rows(path,rows)
            dump(info,dict(freeze=ref,file=path.name,sha256=digest(path),rows=len(rows)))
        for r in rows:
            audit['cases']+=1
            audit['joint_feasible']+=r['joint'] is not None
            audit['joint_feasible_singleton_infeasible']+=r['joint'] is not None and None in r['single']
            audit['structure_eligible']+=r['structural_positive'] is not None
            audit['structural_positive']+=r['structural_positive'] is True
            audit['mismatches']+=not r['passed']
            timings.append(r['lp_seconds'])
        checks.append(load(info))
        if offset%900==0 or offset+300==len(filtered):
            print('anti4',offset+len(rows),len(filtered),flush=True)
    dump(target/'summary.json',dict(freeze=ref,**audit,full_lp_seconds=sum(timings),elapsed_seconds=perf_counter()-begin,
         input_hashes=receipt['inputs'],total_distinct_images=2900,shards=checks))


def l1(assets,local,ref):
    for ds,models in [('common',('vit','siglip','oidv2')),('coco',('vit','rn50','siglip'))]:
        for model in models:
            target=local/f'l1-{ds}-{model}'
            target.mkdir(exist_ok=True)
            begin=perf_counter()
            ids,g,v,_,meta=inputs(assets,local,ds,model)
            scores=np.rint(np.ldexp(v,40)).astype(np.int64)*25
            boxes=EdgeBoxes(g.n,list(zip(g.ep.tolist(),g.ec.tolist(),strict=True)))
            counts=defaultdict(Counter)
            extrema=defaultdict(Counter)
            timings=defaultdict(list)
            parts=[]
            for i in range(0,len(ids),200):
                file=target/f'{i:04}.jsonl.gz'
                info=file.with_suffix('.json')
                if info.exists():
                    rec=load(info)
                    if rec['freeze']!=ref or rec['scores']!=meta['sources']:
                        raise ValueError('L1 checkpoint identity mismatch')
                    rows=list(gz_rows(checked(file,rec['sha256'])))
                else:
                    rows=[]
                    for j in range(i,min(i+200,len(ids))):
                        state=Scores(g,scores[j])
                        q=np.lexsort((g.lex,-scores[j]))[:4].tolist()
                        for t,tau in enumerate(BUDGETS):
                            clocks={}
                            t0=perf_counter()
                            fit=project(state,q,tau)
                            clocks['compressed_seconds']=perf_counter()-t0
                            certified_projection(state,q,tau,fit)
                            single=[boxes.isolated_cost(state.s,[n],tau) for n in q]
                            row=dict(id=ids[j],t=t,q=q,joint=fit,single=single,**clocks)
                            if j<16:
                                t0=perf_counter()
                                obj,res=boxes.lp(state.s,q,tau)
                                row.update(full_graph_seconds=perf_counter()-t0,full_obj=obj,full_residual=res)
                                ok=(obj is None and fit['status']=='infeasible') or (obj is not None and 'lower' in fit and
                                     fit['lower']/SCALE-1e-8<=obj<=fit['upper']/SCALE+1e-8 and res<=1e-8)
                                if not ok:
                                    dump(target/'failure.json',row)
                                    raise ValueError('whole LP vs path compression check failed')
                            rows.append(row)
                    write_rows(file,rows)
                    rec=dict(freeze=ref,scores=meta['sources'],file=file.name,sha256=digest(file),rows=len(rows))
                    dump(info,rec)
                parts.append(rec)
                for r in rows:
                    t=r['t']
                    fit=r['joint']
                    for j,delta in enumerate((BUDGETS[0],BUDGETS[2])):
                        key=t,j
                        c=counts[key]
                        c['N']+=1
                        d=all(x is not None and x<=delta for x in r['single'])
                        status=fit['decision'][j]
                        c['D']+=d
                        c[status]+=1
                        c['singleton_infeasible']+=None in r['single']
                        c['joint_feasible_singleton_infeasible']+=None in r['single'] and status!='infeasible'
                        c['K']+=d and status in ('over','infeasible')
                        c['unresolved_in_D']+=d and status=='uncertain'
                        c['verified_certificate']+='lower' in fit
                        if 'lower' in fit:
                            gap=(fit['upper']-fit['lower'])/SCALE
                            extrema[key]['max_certified_gap']=max(extrema[key]['max_certified_gap'],gap)
                            lower=fit['lower']/SCALE
                            extrema[key]['min_certified_lower']=min(extrema[key].get('min_certified_lower',lower),lower)
                        if 'full_graph_seconds' in r:
                            timings[key].append((r['compressed_seconds'],r['full_graph_seconds'],r['full_residual']))
            table=[]
            for (t,j),c in sorted(counts.items()):
                timings2=timings[t,j]
                table.append(dict(dataset=ds,model=model,tau=TAUS[t],delta=(.15,.30)[j],
                   **rate_fields(c['N'],c['D'],c['K']),**{a:c[a] for a in ('within','over','infeasible','uncertain',
                      'singleton_infeasible','joint_feasible_singleton_infeasible','unresolved_in_D','verified_certificate')},
                   **extrema[t,j],reference_count=len(timings2),max_full_graph_residual=max((p[2] or 0 for p in timings2),default=0),
                   median_reference_full_lp_seconds=float(np.median([p[1] for p in timings2])),
                   median_reference_compressed_seconds=float(np.median([p[0] for p in timings2]))))
            dump(target/'summary.json',dict(freeze=ref,rows=table,parts=parts,elapsed_seconds=perf_counter()-begin))
            print('L1',ds,model,len(ids),'images',flush=True)


def ablation(assets,local,ref):
    started=perf_counter()
    ids,g,v,_,_=inputs(assets,local,'common','vit')
    full_links=list(zip(g.ep.tolist(),g.ec.tolist(),strict=True))
    ranks=sorted(full_links,key=lambda pair:sha256(f'qarc-next010-edges-20261227:{g.mids[pair[0]]}:{g.mids[pair[1]]}'.encode()).hexdigest())
    graphs=[g]
    for fraction in (.1,.2):
        remove=set(ranks[:int(len(ranks)*fraction)])
        keep=[(g.mids[a],g.mids[b]) for a,b in full_links if (a,b) not in remove]
        graphs.append(graph_data(list(g.mids),keep))
    boxes=[EdgeBoxes(x.n,list(zip(x.ep.tolist(),x.ec.tolist(),strict=True))) for x in graphs]
    grid=np.rint(np.ldexp(v,40)).astype(np.int64)*25
    rows=[]
    stats=defaultdict(Counter)
    pair_rows=defaultdict(list)
    for i,key in enumerate(ids):
        q=np.lexsort((g.lex,-grid[i]))[:4].tolist()
        states=[Scores(graph,grid[i]) for graph in graphs]
        for t,tau in enumerate(BUDGETS):
            outcomes=[]
            for j,state in enumerate(states):
                joint,sets=state.l0(q,tau)
                s=state.singletons(q,tau,False)
                if i<100:
                    exact,minimizers=raw_enum(state.s,q,tau,graphs[j],boxes[j].layers)
                    if exact!=joint or (minimizers and tuple(sets) not in minimizers):
                        raise ValueError('edge ablation optimum independent failure')
                d=all(x in (0,1) for x in s)
                k=d and (joint is None or joint>1)
                outcomes.append((d,k))
                counter=stats[t,j]
                counter['D']+=d
                counter['K']+=k
                counter['joint_infeasible']+=joint is None
                counter['singleton_infeasible']+=None in s
                counter['joint_feasible_singleton_infeasible']+=joint is not None and None in s
                rows.append(dict(id=key,t=t,drop=(0,.1,.2)[j],q=q,l0=joint,single=s,edits=sets))
            for j in (1,2):
                if outcomes[0][0] and outcomes[j][0]:
                    pair_rows[t,j].append(int(outcomes[j][1])-int(outcomes[0][1]))
    rng=np.random.default_rng(20261227)
    table=[]
    for (t,j),c in sorted(stats.items()):
        vals=np.array(pair_rows[t,j])
        if len(vals):
            boot=[float(vals[rng.integers(0,len(vals),len(vals))].mean()) for _ in range(2000)]
            ci=np.quantile(boot,[.025,.975]).tolist()
        else:
            ci=None
        table.append(dict(tau=TAUS[t],drop=(0,.1,.2)[j],edges=len(graphs[j].ep),
           **rate_fields(len(ids),c['D'],c['K']),**{k:c[k] for k in ('joint_infeasible','singleton_infeasible','joint_feasible_singleton_infeasible')},
           common_D=len(vals) if j else None,paired_delta=float(vals.mean()) if len(vals) else None,ci=ci))
    target=local/'ablation'
    target.mkdir(exist_ok=True)
    write_rows(target/'rows.jsonl.gz',rows)
    dump(target/'summary.json',dict(freeze=ref,engine='nested edge removal fixed on shared graph',rows=table,
         seed='qarc-next010-edges-20261227',removed_ranked_edges=[[g.mids[a],g.mids[b]] for a,b in ranks[:int(len(ranks)*.2)]],
         direct_enum_cases=900,raw_sha256=digest(target/'rows.jsonl.gz'),elapsed_seconds=perf_counter()-started))
    print('Ablation',len(rows),'bundle-budget evaluations',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--mode',choices=('anti4','l1','ablation'),required=True)
    args=p.parse_args()
    bound('secondary-freeze.json',args.freeze)
    globals()[args.mode](args.assets,args.out,args.freeze)
