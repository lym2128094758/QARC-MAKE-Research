"""Real-score cells, independent verification, and audio edge perturbations."""
import argparse
from collections import Counter
import numpy as np

from core import path_solve,edge_solve,edges_stats,opt,top
from datasets import audio,coco,oi,recipes
from io_long import REPO,abbreviated,dump,dump_rows,e,interval,rank,read,rows,token
from io11 import EPS,SCALE,TAU
from models import grid
from oracle import Dag
from protocol import cells, SEED

ANCHOR={'vit':(2795,121),'siglip':(174,19),'oidv2':(2431,3)}
RAIN=(('/m/0838f','/m/06mb1'),('/m/06mb1','/m/07r10fb'))


def rate(n,d,k):
    if not 0<=k<=d<=n:
        raise ValueError('invalid K/D/N')
    return dict(N=n,D=d,K=k,D_N=d/n if n else None,K_N=k/n if n else None,K_D=k/d if d else None,
                D_N_CI=interval(d,n),K_N_CI=interval(k,n),K_D_CI=interval(k,d))


def solve(graph,s,q,tau,eps,exact=False):
    result=[]
    for a in range(0,len(s),128):
        args=graph,s[a:a+128],q[a:a+128],tau,eps
        d,f=(edge_solve if exact else path_solve)(*args)
        v,t=opt(f)
        result.append((d,f,v,t))
    return tuple(np.concatenate([r[j] for r in result]) for j in range(4))


def pair_masks(d,value):
    return d&((value<0)|(value>1))


def diagnostics(graph,s,tau,eps):
    data=[edges_stats(graph,s[i:i+128],tau,eps) for i in range(0,len(s),128)]
    return [np.concatenate([r[j] for r in data]) for j in range(2)]


def calibration(assets,out,ds,model,tier):
    ids,axis,links,data,fixed,meta={'OI':lambda:oi(assets,model),'COCO':lambda:coco(assets,model),'FSD':lambda:audio(assets)}[ds]()
    graph=Dag(axis,links)
    assert (len(axis),len(links),len(ids))=={'OI':(545,491,3000),'COCO':(174,101,3998),'FSD':(36,27,219)}[ds]
    definitions=cells(ds,model,tier)
    recipes_input=sorted({r['recipe'] for r in definitions if not r['reason']})
    mapped,params=recipes(ds,data,meta,recipes_input)
    new={}
    for name in recipes_input:
        if name=='fivefold' and ds=='OI':
            new[name]=meta['grid']
        elif mapped[name] is not None:
            new[name]=grid(mapped[name])
    fixed_q=top(fixed,axis)
    units=[token(ds,k) for k in ids]
    dump(out/'local-ids.json',dict(zip(units,ids,strict=True)))
    public=[]
    summary=[]
    all_positives=0
    checks=0
    for cell in definitions:
        recipe,track,t=cell['recipe'],cell['track'],cell['tau']
        if cell['reason'] or recipe not in new:
            summary.append(dict(cell,status='NA',reason=cell['reason'] or '训练折缺少每类至少30个已知标签',
                           executed=0,reused=0,failed=0,unresolved=0,N=None,D=None,K=None))
            continue
        s=new[recipe]
        i=(.15,.20,.30).index(t)
        tau=TAU[i]
        epsilon=EPS
        if recipe=='cos_raw_numeric':
            tau//=2
            epsilon//=2
        q=fixed_q if track=='fixed' else top(s,axis)
        d,f,v,masks=solve(graph,s,q,tau,epsilon)
        hits=pair_masks(d,v)
        samples=sorted(np.flatnonzero(~hits),key=lambda j:rank(SEED,ds,model,recipe,track,t,ids[j]))[:100]
        check=np.r_[np.flatnonzero(hits),np.asarray(samples,dtype=int)]
        di,fi,vi,mi=solve(graph,s[check],q[check],tau,epsilon,exact=True)
        if not (np.array_equal(di,d[check]) and np.array_equal(fi,f[check])):
            bad=int(check[np.flatnonzero((di!=d[check])|np.any(fi!=f[check],axis=1))[0]])
            dump(out/'first-discrepancy.json',dict(unit=units[bad],cell=cell,query=q[bad].tolist(),
                 note='path-vs-raw-edge feasibility bitmaps disagree; scores remain in local cache'))
            raise ValueError('independent visual feasibility disagreement')
        if recipe.startswith('cos_raw'):
            # Direct in native coordinates via x=2y-1; full range [-SCALE,SCALE].
            ii=q[check]
            native=2*s[check]-SCALE
            nd,nf=edge_solve(graph,native,ii,2*tau,2*epsilon,lo_limit=-SCALE,hi_limit=SCALE)
            if not (np.array_equal(nd,di) and np.array_equal(nf,fi)):
                raise ValueError('raw cosine equivalence check failed')
        if ds=='OI' and t==.20 and track=='fixed':
            expected=ANCHOR[model] if recipe=='fivefold' else ((2912,4) if (model,recipe)==('siglip','native') else None)
            if expected and expected!=(int(d.sum()),int(hits.sum())):
                dump(out/'first-discrepancy.json',dict(cell=cell,expected=expected,observed=[int(d.sum()),int(hits.sum())]))
                raise ValueError('visual archived anchor differs')
        reason,worst=diagnostics(graph,s,tau,epsilon)
        all_positives+=int(hits.sum())
        checks+=len(check)
        summary.append(dict(cell,status='PASS',executed=len(ids),reused=0,failed=0,unresolved=0,
             checks=len(check),positive_checks=int(hits.sum()),joint_infeasible=int((v<0).sum()),
             topology_support={'direct':int((reason==2).sum()),'multihop_only':int((reason==1).sum())},
             **rate(len(ids),int(d.sum()),int(hits.sum()))))
        for j,key in enumerate(units):
            idx=int(worst[j])
            public.append(dict(u=key,r=recipe,t=t,q=track,a=sorted(map(int,q[j])),d=int(d[j]),k=int(hits[j]),
                o=int(v[j]),m=int(masks[j]),x=int(reason[j]),p=([int(graph.path_left[idx]),int(graph.path_right[idx])] if reason[j] else None)))
        print(ds,model,tier,recipe,track,t,int(d.sum()),int(hits.sum()),flush=True)
    dump_rows(out/'samples.jsonl.gz',public)
    dump(out/'statistics.json',dict(dataset=ds,model=model,tier=tier,cells=summary,parameters=params,
         score_grid=SCALE,axis=axis,checks=checks,positives=all_positives))


def audio_edges(assets,out):
    ids,axis,links,_,_,meta=audio(assets)
    links=[tuple(edge) for edge in links]
    base=Dag(axis,links)
    s=meta['grid']
    q=top(s,axis)
    units=[token('FSD',k) for k in ids]
    dump(out/'local-ids.json',dict(zip(units,ids,strict=True)))
    if len(set(links))!=27 or any(r not in links for r in RAIN):
        raise ValueError('invalid FSD universe or Rain path')
    graphs=[(),*((r,) for r in sorted(links)),RAIN]
    if len({abbreviated(sorted(set(links)-set(x))) for x in graphs})!=29:
        raise ValueError('edge deletions did not yield 29 unique graph hashes')
    rain_nodes={axis.index(m) for pair in RAIN for m in pair}
    target={axis.index(m) for m in RAIN[-1]}
    output=[]
    variants=[]
    baseline={}
    focus=[]
    base_checks=[(209,0),(213,2),(218,5)]
    for variant,removed in enumerate(graphs):
        links2=sorted(set(links)-set(removed))
        graph=Dag(axis,links2)
        alternatives={a+'>'+b:(axis.index(a),axis.index(b)) in graph.distance for a,b in removed}
        direct_branch=[]
        for jj,labels in enumerate(q):
            query=set(labels.tolist())
            direct_branch.append((bool(query&rain_nodes),
                    any((a,b) in graph.distance or (b,a) in graph.distance for a in query for b in query if a!=b)))
        rain,comparable=np.array(direct_branch,dtype=bool).T
        for j,tau in enumerate(TAU):
            d,f,v,masks=solve(graph,s,q,tau,EPS)
            di,fi,_,_=solve(graph,s,q,tau,EPS,exact=True)
            if not (np.array_equal(d,di) and np.array_equal(f,fi)):
                bad=np.flatnonzero((d!=di)|np.any(f!=fi,axis=1))[0]
                dump(out/'first-discrepancy.json',dict(removed=removed,t=j,u=units[bad],query=q[bad].tolist()))
                raise ValueError('audio independent 16-mask disagreement')
            h=pair_masks(d,v)
            if variant==0:
                if (int(d.sum()),int(h.sum()))!=base_checks[j]:
                    raise ValueError('audio historical anchor differs')
                baseline[j]=d,h
                for k in np.flatnonzero(h):
                    editsets=[{int(q[k,z]) for z in range(4) if m&(1<<z)} for m in range(16) if masks[k]&(1<<m)]
                    if editsets!=[target]:
                        raise ValueError('audio expected unique Rain/Raindrop edit set differs')
                    focus.append(dict(u=units[k],t=j,query=sorted(axis[p] for p in q[k]),edits=sorted(axis[p] for p in target)))
            bd,bk=baseline[j]
            eligible=bd&d
            stats=rate(len(ids),int(d.sum()),int(h.sum()))
            def support(mask):
                return dict(opportunity=int(mask.sum()),**rate(int(mask.sum()),int((mask&d).sum()),int((mask&h).sum())))
            variants.append(dict(variant=variant,removed=removed,graph_sha=abbreviated(links2),tau=(.15,.20,.30)[j],
               alternatives=alternatives,**stats,common_D=int(eligible.sum()),new_D=int((~bd&d).sum()),exit_D=int((bd&~d).sum()),
               gain_common=int((eligible&h&~bk).sum()),loss_common=int((eligible&bk&~h).sum()),
               newly_eligible_positive=int((~bd&h).sum()),exited_positive=int((~d&bk).sum()),
               no_rain=support(~rain),outside_comparable=support(~rain&comparable),rain=support(rain)))
            for k,uid in enumerate(units):
                output.append(dict(u=uid,g=variant,t=j,a=sorted(map(int,q[k])),d=int(d[k]),k=int(h[k]),
                     o=int(v[k]),m=int(masks[k]),rain=int(rain[k]),c=int(comparable[k])))
        print('audio graph',variant,'verified',flush=True)
    if (len(output),len({r['u'] for r in focus}),len({tuple(r['query']) for r in focus}))!=(19053,7,3):
        raise ValueError('audio event and bundle units disagree')
    dump_rows(out/'samples.jsonl.gz',output)
    dump(out/'statistics.json',dict(variants=variants,positive=focus,axis=axis,edges=sorted(links),
         rows=len(output),independent_subset_checks=16*len(output)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('branch',choices=('calibration','audio'))
    p.add_argument('--assets',required=True,type=__import__('pathlib').Path)
    p.add_argument('--out',required=True,type=__import__('pathlib').Path)
    p.add_argument('--dataset')
    p.add_argument('--model')
    p.add_argument('--tier',choices=('primary','expanded'))
    a=p.parse_args()
    if a.branch=='audio':
        audio_edges(a.assets,a.out)
    else:
        calibration(a.assets,a.out,a.dataset,a.model,a.tier)


if __name__=='__main__':
    main()
