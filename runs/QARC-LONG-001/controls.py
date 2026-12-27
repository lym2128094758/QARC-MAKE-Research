"""Published-archive gates and withdrawal observation masks."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from io_long import REPO,bound,dump,dump_rows,e,rank,read,rows,token
from rebuild import ap


def anchor(out,smoke=False):
    file=e(REPO,'011')/'tables-rebuilt.json'
    result=read(file)
    defs={('vit','fixed_vit'):(2795,121),('siglip','fixed_vit'):(174,19),('oidv2','fixed_vit'):(2431,3)}
    actual={}
    for model,family in defs:
        item=next(r['counts'] for r in result['L0'] if r['dataset']=='common'
                  and (r['model'],r['family'],r['k'],r['tau'])==(model,family,4,'0.20'))
        actual[model]=(item['D'],item['K'])
        if actual[model]!=defs[model,family]:
            raise ValueError('published visual anchor disagrees')
    indices=read(e(REPO,'010')/'visual-run-index.json')['runs']
    entry=next(r for r in indices if r['dataset']=='common' and r['model']=='siglip')
    p=bound(e(REPO,'010')/entry['raw'],entry['raw_sha256'])
    n=d=k=0
    for r in rows(p):
        if (r['t'],r['k'],r['f'])!=(1,4,'fixed_vit'):
            continue
        ok=all(v in (0,1) for v in r['single'])
        n+=1
        d+=ok
        k+=ok and (r['joint'] is None or r['joint']>1)
        if smoke and n==64:
            break
    if not smoke and (n,d,k)!=(3000,174,19):
        raise ValueError('raw archive SigLIP baseline disagrees')
    dump(out/'statistics.json',dict(signature='historical data replay',raw_rows=n,D=d,K=k,archive_anchors=actual))
    print('Archive validated',n,d,k,flush=True)


def m5(out):
    paths=[(ds,delta,e(REPO,'008')/f'{ds}-m5-delta{delta}.jsonl.gz') for ds in ('old','coco') for delta in (0,1)]
    pub=e(REPO,'010')
    own=read(pub/'m5-fit-summary.json')['raw_sha256']['m5-common']
    paths.append(('common',None,bound(pub/'m5-common.raw.jsonl.gz',own)))
    policy=('exact','lowest','violation','random')
    masks=defaultdict(lambda:defaultdict(Counter))
    observations=defaultdict(list)
    bounds=defaultdict(list)
    chosen=defaultdict(list)
    gross=Counter()
    for ds,default_delta,file in paths:
        for r in rows(file):
            labs={int(k):{'direct_positive':1,'explicit_negative':0}.get(v,v) for k,v in r['labels'].items()}
            q=sorted(r.get('query',r.get('q')))
            key=ds,r.get('model','vit'),r.get('delta',default_delta)
            u=token(ds,r['id'])
            outcomes=r.get('results',r.get('policies'))
            count=len(outcomes['random'])
            if count!=50:
                raise ValueError('expected 50 draws')
            def kept(x):
                if not x or x['status']!='feasible':
                    return {}
                left=sorted(set(q)-set(x['removed']))
                return dict(zip(left,x['displayed'],strict=True))
            deterministic={k:kept(outcomes[k]) for k in policy[:3]}
            repeats=[kept(x) for x in outcomes['random']]
            det=set.intersection(*(set(x) for x in deterministic.values()))
            full=det.intersection(*repeats)
            random=set.intersection(*(set(x) for x in repeats))
            known={i:y for i,y in labs.items() if y in (0,1)}
            gross[key]+=1
            for name,retained in dict(deterministic,random_all=random,det=det,full=full).items():
                obs=[]
                for i in q:
                    y=known.get(i,-1)
                    if i in retained:
                        c=masks[key][name,i]
                        c['cells']+=1
                        c['known_positive']+=y==1
                        c['known_negative']+=y==0
                        c['unknown']+=y==-1
                        if name=='full' and y==-1:
                            chosen[key,i].append(u)
                    obs.append([i,int(i in retained),y])
                observations[key].append(dict(u=u,mask=name,cells=obs))
            # Per draw, shared deterministic mask; cluster by the input image.
            pairs=[]
            for draw in repeats:
                support=det.intersection(draw).intersection(known)
                record={}
                for name,shown in dict(deterministic,random=draw).items():
                    pred=[(known[i],shown[i]) for i in support]
                    record[name]=ap(pred)[0] if pred else None
                pairs.append(dict(known=len(support),f1=record))
            per_repeat=[]
            for name in policy[:3]:
                values=[x['f1']['random']-x['f1'][name] for x in pairs if x['f1']['random'] is not None and x['f1'][name] is not None]
                per_repeat.append(dict(comparator=name,draws=len(values),mean=float(np.mean(values)) if values else None))
            observations[key].append(dict(u=u,mask='random_repeats',results=pairs))
            bounds[key].append(dict(u=u,full_cells=len(full),det_cells=len(det),per_repeat=per_repeat))
    public=[]
    stats=[]
    for key,ob in sorted(observations.items()):
        ds,model,delta=key
        public.extend(dict(dataset=ds,model=model,delta=delta,**r) for r in ob)
        names={}
        for name in ('exact','lowest','violation','random_all','det','full'):
            classes=[]
            for (m,c),values in sorted(masks[key].items()):
                if m!=name:
                    continue
                cpos,cneg,unknown=(values[x] for x in ('known_positive','known_negative','unknown'))
                cost=int(cpos==0)+int(cneg==0)
                possible=values['cells']>=2 and cost<=unknown
                candidates=sorted(chosen[key,c],key=lambda u:rank('m5',u,c))[:cost] if possible and name=='full' else []
                classes.append(dict(label=c,**values,known_both=bool(cpos and cneg),possible=bool(possible),
                      minimum_new_labels=cost if possible else None,priority_mask_tokens=candidates))
            names[name]=dict(cells=sum(x['cells'] for x in classes),actual_AP_classes=sum(x['known_both'] for x in classes),
                  attainable_AP_classes=sum(x['possible'] for x in classes),classes=classes)
        comps={}
        for name in policy[:3]:
            v=[j['mean'] for b in bounds[key] for j in b['per_repeat'] if j['comparator']==name and j['mean'] is not None]
            rng=np.random.default_rng(20261228)
            ci=np.quantile(np.asarray(v)[rng.integers(len(v),size=(2000,len(v)))].mean(axis=1),[.025,.975]).tolist() if v else None
            comps[name]=dict(images=len(v),random_minus_comparator=float(np.mean(v)) if v else None,CI=ci)
        stats.append(dict(dataset=ds,model=model,delta=delta,images=gross[key],masks=names,random_paired_image_clusters=comps))
    dump_rows(out/'samples.jsonl.gz',public)
    dump(out/'statistics.json',dict(groups=stats,cost='Missing signs are a lower bound under favorable labels; actual labels may increase work. Empty intersections need a different legitimate evaluation cohort.'))
    print('M5 groups',len(stats),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('smoke','expected-failure','archive','m5'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='expected-failure':
        raise ValueError('deliberate scheduler acceptance fault, no research branch altered')
    if a.mode=='m5':
        m5(a.out)
    else:
        anchor(a.out,smoke=a.mode=='smoke')


if __name__=='__main__':
    main()
