"""Rebuild aggregates from pseudonymized records and render examinable figures."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import io

import numpy as np
from io_long import HERE,atomic,digest,dump,interval,read,rows
from science import rate


def write_csv(path,items):
    if not items:
        return
    buf=io.StringIO(newline='')
    keys=list(dict.fromkeys(k for r in items for k in r))
    w=csv.DictWriter(buf,keys,lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    atomic(path,buf.getvalue().encode())


def boot(left,right,dleft,dright,draw,pop=False):
    support=dleft&dright
    delta=right.astype(int)-left
    if pop:
        z=delta[draw].mean(axis=1)
        point=delta.mean()
        n=len(delta)
    else:
        numer=(delta*support)[draw].sum(axis=1)
        denom=support[draw].sum(axis=1)
        z=numer[denom>0]/denom[denom>0]
        point=delta[support].mean() if support.any() else None
        n=int(support.sum())
    return dict(N=n,delta=float(point) if point is not None else None,
                CI=np.quantile(z,[.025,.975]).tolist() if z.size else None,
                bootstrap_effective=int(z.size))


def compare(left,right,draw):
    ld,lk=left[:,0].astype(bool),left[:,1].astype(bool)
    rd,rk=right[:,0].astype(bool),right[:,1].astype(bool)
    states=np.zeros((3,3),int)
    np.add.at(states,(ld*1+lk,rd*1+rk),1)
    total=states.sum()
    shared=int(states[1:,1:].sum())
    gains=int(states[1,2])
    losses=int(states[2,1])
    enters=int(states[0,2])
    exits=int(states[2,0])
    diff=int(rk.sum()-lk.sum())
    if total!=len(ld) or gains-losses+enters-exits!=diff:
        raise ValueError('paired transitions fail marginal reconstruction')
    return dict(eligibility_2x2=[[int(states[0,0]),int(states[0,1:].sum())],
                               [int(states[1:,0].sum()),shared]],states_3x3=states.tolist(),
         left=rate(len(ld),int(ld.sum()),int(lk.sum())),right=rate(len(rd),int(rd.sum()),int(rk.sum())),
         gained_common=gains,lost_common=losses,new_eligible_K=enters,exit_K=exits,net_K=diff,
         delta_rate_conditional=(float(rk.sum()/rd.sum()-lk.sum()/ld.sum()) if ld.any() and rd.any() else None),
         fixed_common=boot(lk,rk,ld,rd,draw),all_images=boot(lk,rk,ld,rd,draw,True),unresolved=0)


def rebuild(work,receipts, figures_root=None):
    evidence=HERE/'evidence'
    evidence.mkdir(exist_ok=True)
    master=[]
    matrices={}
    unique={}
    detail={}
    checks=[]
    for name,r in receipts.items():
        if r['status']!='PASS' or not name.startswith('cal-'):
            continue
        path=Path(r['path'])
        stats=read(path/'statistics.json')
        ds,m=stats['dataset'],stats['model']
        data=defaultdict(dict)
        for row in rows(path/'samples.jsonl.gz'):
            key=row['r'],row['q'],row['t']
            if row['u'] in data[key] or not 0<=row['k']<=row['d']<=1 or not -1<=row['o']<=4:
                raise ValueError(f'{name} has invalid raw key or state')
            expect=row['d'] and (row['o']<0 or row['o']>1)
            if bool(expect)!=bool(row['k']) or ((row['o']<0)!=(row['m']==0)):
                raise ValueError(f'{name} has contradictory raw witness state')
            data[key][row['u']]=row
        for item in stats['cells']:
            key=item['recipe'],item['track'],item['tau']
            if item['status']=='PASS':
                block=data.pop(key)
                ids=sorted(block)
                cell=[block[u] for u in ids]
                vals=np.array([[x['d'],x['k']] for x in cell],dtype=np.int8)
                verify=rate(len(ids),int(vals[:,0].sum()),int(vals[:,1].sum()))
                if any(item[k]!=v for k,v in verify.items()):
                    raise ValueError(f'{name} reconstructed cell differs: {key}')
                matrices[ds,m,*key]=ids,vals
                if ds=='OI' and m=='siglip' and key[0] in ('fivefold','native') and key[1]=='fixed':
                    detail[key[0],key[2]]=cell
                bucket=unique.setdefault((ds,m,*key[:2]),{})
                for x in cell:
                    flags=bucket.setdefault((x['u'],tuple(x['a'])),[0,0])
                    flags[0]|=x['d']
                    flags[1]|=x['k']
            master.append(item)
        if data:
            raise ValueError(f'extra unpublished rows in {name}')
        checks.append(dict(task=name,independent_checks=stats['checks'],positives=stats['positives']))
    merged_unique=[dict(dataset=key[0],model=key[1],recipe=key[2],track=key[3],
                    **rate(len(v),sum(x[0] for x in v.values()),sum(x[1] for x in v.values()))) for key,v in sorted(unique.items())]
    paired=[]
    draws={}
    def con(left,right,label):
        if left not in matrices or right not in matrices:
            return
        ids,l=matrices[left]
        ids2,r=matrices[right]
        if ids!=ids2:
            raise ValueError('pair axes differ')
        n=len(ids)
        if n not in draws:
            draws[n]=np.random.default_rng(20261228).integers(n,size=(2000,n),dtype=np.int32)
        paired.append(dict(label=label,left_key=left,right_key=right,**compare(l,r,draws[n])))
    for ds,m,recipe,track,t in sorted(matrices):
        if recipe=='fivefold':
            con((ds,m,recipe,track,t),(ds,m,'independent',track,t),'fold_to_independent')
        if ds=='OI' and m=='siglip' and recipe=='fivefold' and track=='fixed':
            con((ds,m,recipe,track,t),(ds,m,'native',track,t),'SigLIP_transition')
        if recipe=='affine':
            equal=(ds,m,'cos_raw_equal',track,t)
            if equal in matrices and not np.array_equal(matrices[equal][1],matrices[ds,m,recipe,track,t][1]):
                raise ValueError('same-scale raw cosine/affine mismatch')
    from itertools import combinations
    for recipe in sorted({x[2] for x in matrices if x[0]=='OI'}):
        for a,b in combinations(('vit','siglip','oidv2'),2):
            for t in (.15,.20,.30):
                con(('OI',a,recipe,'fixed',t),('OI',b,recipe,'fixed',t),'within_recipe_common_support')
    paths=[]
    for (mode,tau),items in sorted(detail.items()):
        c=Counter((r['x'],tuple(r['p'])) for r in items if r['p'])
        for (reason,pair),n in c.most_common():
            example=next(r['u'] for r in items if r['p']==list(pair) and r['x']==reason)
            paths.append(dict(mapping=mode,tau=tau,reason='direct' if reason==2 else 'multihop_only',
                              first=pair[0],last=pair[1],count=n,example=example))
    audio=None
    if receipts.get('audio',{}).get('status')=='PASS':
        path=Path(receipts['audio']['path'])
        audio=read(path/'statistics.json')
        raw=defaultdict(dict)
        for r in rows(path/'samples.jsonl.gz'):
            key=r['g'],r['t']
            if r['u'] in raw[key] or not 0<=r['k']<=r['d']<=1:
                raise ValueError('audio row duplicate or counts out of order')
            raw[key][r['u']]=r
        if sum(map(len,raw.values()))!=19053:
            raise ValueError('audio row count differs')
        for x in audio['variants']:
            t=(.15,.20,.30).index(x['tau'])
            block=raw[x['variant'],t]
            base=raw[0,t]
            support=[u for u,r in block.items() if r['d'] and base[u]['d']]
            shared=sum(block[u]['k']-base[u]['k'] for u in support)
            if (sum(r['d'] for r in block.values()),sum(r['k'] for r in block.values()),len(support),shared)!=(
                    x['D'],x['K'],x['common_D'],x['gain_common']-x['loss_common']):
                raise ValueError('audio marginal/common-support replay differs')
        audio['independent_raw_rebuild']='19053 rows, 87 conditions'
    m5=None
    if receipts.get('m5',{}).get('status')=='PASS':
        p=Path(receipts['m5']['path'])
        m5=read(p/'statistics.json')
        count=Counter()
        known=Counter()
        coverage=Counter()
        historical=read(HERE.parent/'QARC-NEXT-011/evidence/tables-rebuilt.json')['M5']
        for r in rows(p/'samples.jsonl.gz'):
            if r['mask']!='random_repeats':
                idx=r['dataset'],r['model'],r['delta'],r['mask']
                count[idx]+=sum(x[1] for x in r['cells'])
                observed=sum(x[1] and x[2] in (0,1) for x in r['cells'])
                known[idx]+=observed
                coverage[idx]+=observed>0
        for r in m5['groups']:
            group=r['dataset'],r['model'],r['delta']
            for name,v in r['masks'].items():
                idx=(*group,name)
                if v['cells']!=count[idx] or known[idx]!=sum(x['known_positive']+x['known_negative'] for x in v['classes']):
                    raise ValueError('M5 potential/known-mask totals do not replay')
                v.update(known_cells=known[idx],known_bundle_coverage=coverage[idx]/r['images'])
            r['deterministic_common_F1_NEXT011']={h['method']:h['deterministic_common_f1'] for h in historical
                if (h['dataset'],h['model'],h['delta'])==group and h['method']!='random'}
            r['full_strategy_common_F1']=None if known[(*group,'full')]==0 else 'see per-case audit'
    result=dict(cells=master,unique_bundles=merged_unique,paired=paired,reasons=paths,
                audio=audio,m5=m5,independent_checks=checks,
                methods='Exploratory; D=0 rates null; draw columns share pseudonymous unit order across budgets. Wilson within cells. Paired bootstrap is unadjusted.')
    write_csv(evidence/'calibration.csv',master)
    write_csv(evidence/'bundle-counts.csv',merged_unique)
    write_csv(evidence/'siglip-paths.csv',paths)
    if audio:
        write_csv(evidence/'audio-conditions.csv',audio['variants'])
    if receipts.get('audio-branches',{}).get('status')=='PASS':
        supplement=read(Path(receipts['audio-branches']['path'])/'statistics.json')
        write_csv(evidence/'audio-branches.csv',supplement['rows'])
        if audio:
            audio['branch_opportunities']=supplement
    if m5:
        write_csv(evidence/'m5-masks.csv',[dict(dataset=r['dataset'],model=r['model'],delta=r['delta'],mask=m,
               cells=x['cells'],known_cells=x['known_cells'],known_bundle_coverage=x['known_bundle_coverage'],
               actual_AP_classes=x['actual_AP_classes'],attainable_AP_classes=x['attainable_AP_classes'])
               for r in m5['groups'] for m,x in r['masks'].items()])
    reviewed=[read(Path(row['path'])/'statistics.json') for name,row in receipts.items()
              if row['status']=='PASS' and name.startswith('full-')]
    result['full_visual_verification']=reviewed
    dump(evidence/'results.json',result)
    if figures_root:
        from plot_long import render,checks as visual_checks
        render(result,figures_root)
        test=work/'figure-replay'
        render(read(evidence/'results.json'),test)
        dump(evidence/'figure-checks.json',visual_checks(figures_root,test))
    return result
