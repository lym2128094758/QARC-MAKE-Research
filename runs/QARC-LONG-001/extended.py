"""Full archived visual top-4 audit and original audio branch opportunity table."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from io_long import EPS,SCALE,dump,e,interval,read,rows,token,REPO
from io11 import TAU
from science import ANCHOR,diagnostics,rate,solve
from core import top
from datasets import audio,coco,oi,recipes
from models import grid
from oracle import Dag


def full_visual(ds,model,assets,local,out):
    ids,axis,edges,raw,fixed,meta=oi(assets,model) if ds=='OI' else coco(assets,model)
    graph=Dag(axis,edges)
    unit=[token(ds,k) for k in ids]
    byid={u:i for i,u in enumerate(unit)}
    fixed_q=top(fixed,axis)
    receipts=read(local/'receipts.json')
    outputs={}
    for tier in ('primary','expanded'):
        name=f'cal-{ds}-{model}-{tier}'
        receipt=receipts.get(name,{})
        if receipt.get('status')!='PASS':
            raise FileNotFoundError(f'accepted calibration dependency absent: {name}')
        for r in rows(Path(receipt['path'])/'samples.jsonl.gz'):
            key=r['r'],r['q'],r['t']
            bit=outputs.setdefault(key,{})
            bit[r['u']]=r
    maps,params=recipes(ds,raw,meta,sorted({k[0] for k in outputs}))
    evidence=[]
    for (recipe,track,t),block in sorted(outputs.items()):
        if len(block)!=len(unit) or set(block)!=byid.keys():
            raise ValueError('published unit axis differs in full visual check')
        s=meta['grid'] if ds=='OI' and recipe=='fivefold' else grid(maps[recipe])
        q=fixed_q if track=='fixed' else top(s,axis)
        tau=TAU[(.15,.2,.3).index(t)]
        eps=EPS
        if recipe=='cos_raw_numeric':
            tau//=2
            eps//=2
        d,_,value,optima=solve(graph,s,q,tau,eps,exact=True)
        for j,u in enumerate(unit):
            r=block[u]
            hit=d[j] and (value[j]<0 or value[j]>1)
            if (bool(d[j]),bool(hit),int(value[j]),int(optima[j]),sorted(map(int,q[j])))!=(bool(r['d']),bool(r['k']),r['o'],r['m'],r['a']):
                dump(out/'first-discrepancy.json',dict(unit=u,cell=[ds,model,recipe,track,t],archived=r,
                     raw_edge=dict(d=int(d[j]),k=int(hit),o=int(value[j]),m=int(optima[j]))))
                raise ValueError(f'full visual raw-edge mismatch: {ds} {model} {recipe} {track} {t}')
        evidence.append(dict(recipe=recipe,track=track,tau=t,verified=len(unit),optimum_and_ties=True))
        print(ds,model,recipe,track,t,'all',len(unit),'verified',flush=True)
    dump(out/'statistics.json',dict(dataset=ds,model=model,cells=evidence,
         verified=sum(r['verified'] for r in evidence),method='direct raw edge for all 16 release subsets, shared D from unrestricted background'))


def audio_branches(assets,local,out):
    ids,axis,edges,_,_,meta=audio(assets)
    dag=Dag(axis,edges)
    score=meta['grid']
    q=top(score,axis)
    units=[token('FSD',i) for i in ids]
    byid={u:i for i,u in enumerate(units)}
    r=read(local/'receipts.json')['audio']
    base=[u for u in rows(Path(r['path'])/'samples.jsonl.gz') if u['g']==0]
    parents={b for a,b in dag.edges}
    roots=sorted(set(range(dag.n))-parents)
    results=[]
    for root in roots:
        desc={root}|{b for a,b in dag.distance if a==root}
        for j,tau in enumerate(TAU):
            count=Counter()
            for record in base:
                if record['t']!=j:
                    continue
                i=byid[record['u']]
                nodes=desc.intersection(q[i])
                if not nodes:
                    continue
                d,k=bool(record['d']),bool(record['k'])
                active=[(a,b,dist) for (a,b),dist in dag.distance.items() if a in nodes and b in nodes]
                conflict=any(score[i,b]-score[i,a]>dist for a,b,dist in active)
                count.update(enter=1,D=d,K=k,comparable=bool(active),
                             comparable_D=bool(active) and d,comparable_K=bool(active) and k,
                             pinned_query_conflict=conflict,conflict_D=conflict and d,conflict_K=conflict and k)
            results.append(dict(root=axis[root],nodes=len(desc),tau=(.15,.2,.3)[j],**count,
                 frequency=count['K']/count['D'] if count['D'] else None,
                 CIs=interval(count['K'],count['D'])))
    dump(out/'statistics.json',dict(rows=results,interpretation='Branch membership means at least one queried MID at root or descendant. A recording may enter multiple branches; a positive is not attributed causally to all branches entered. Pinned query conflict uses both queried nodes along an original directed path.'))
    print(len(results),'branch x budget summaries from admitted original audio',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('visual','branches'))
    for a in ('assets','local','out'):
        p.add_argument('--'+a,type=Path,required=True)
    p.add_argument('--dataset')
    p.add_argument('--model')
    a=p.parse_args()
    if a.kind=='visual':
        full_visual(a.dataset,a.model,a.assets,a.local,a.out)
    else:
        audio_branches(a.assets,a.local,a.out)


if __name__=='__main__':
    main()
