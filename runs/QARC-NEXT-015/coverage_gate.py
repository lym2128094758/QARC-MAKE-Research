"""Blind M5 coverage screen on the COCO validation images unused by prior M5."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
for name in ('QARC-NEXT-008','QARC-NEXT-011','QARC-NEXT-003','QARC-NEXT-007B'):
    sys.path.append(str(HERE.parent/name))
from io11 import EPS,SCALE,TAU,bound,digest,e,interval,read,rows
from models import coco_scores
from oracle import Dag
from solve import ExternalGraph
from diagnose import Scores
from withdrawal import evaluate_case,RANDOM_SEED

MODELS=('siglip','rn50')
ROLE='validation-only COCO previously unused for M5; separate 1000 fit groups; inputs previously used for L0'
BASE='325d30fca0611f8ec3d5eae184f35f55c13755bb'
BRANCH='https://github.com/lym2128094758/QARC-MAKE-Research.git'
RENDEZVOUS='NEXT-015'


def serial(data):
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()


def save(path,data):
    tmp=path.with_name(path.name+'.part')
    tmp.write_bytes(serial(data))
    tmp.replace(path)


def short(kind, value):
    return sha256(f'{RENDEZVOUS}:{kind}:{value}'.encode()).hexdigest()[:20]


def load_identity():
    cohort=e(REPO,'007B')
    config=read(cohort.parent/'protocol.json')
    projected={r['id']:(r['role'],r['group']) for r in
               rows(bound(cohort/'cohort.jsonl.gz',config['cohort_sha256']))}
    old=set(read(e(REPO,'008')/'coco-m5-summary.json')['event_ids'])
    test={iid for iid,(role,_) in projected.items() if role=='analysis'}
    fit={iid for iid,(role,_) in projected.items() if role=='fit'}
    side=[projected[k][1] for k in sorted(projected)]
    if len(test)!=3998 or len(fit)!=1000 or set(test)&fit or len(set(side))!=4998 or len(old)!=91 or not old<=test:
        raise ValueError('prior COCO fit/analysis/prior M5 admission mismatch')
    clean=sorted(test-old)
    return clean,old,test,fit


def inputs():
    idx=read(e(REPO,'010')/'visual-run-index.json')
    result={}
    for model in MODELS:
        lane=next(x for x in idx['runs'] if (x['dataset'],x['model'])==('coco',model))
        locations={r:(f'QARC-NEXT-010/coco-siglip-{r}/scores.npz' if model=='siglip'
                      else f'QARC-NEXT-007B/rn50-{r}/scores.npz') for r in ('fit','analysis')}
        if model=='rn50':
            ref=e(REPO,'007B')/'rn50-per-image.jsonl.gz'
            receipt=read(e(REPO,'007B')/'artifact-index.json')
            archive_sha=next(d['sha256'] for v in receipt.values() if isinstance(v,dict)
                             for k,d in v.items() if k=='evidence/rn50-per-image.jsonl.gz')
            selector={'mapping':'standardized'}
        else:
            ref=e(REPO,'010')/lane['raw']
            archive_sha=lane['raw_sha256']
            selector={'f':'top'}
        result[model]=dict(score_files=locations, score_sha256=lane['calibration']['sources'],
                           archived_l0=ref.relative_to(REPO).as_posix(),archived_l0_sha256=archive_sha,
                           l0_field='l0' if model=='rn50' else 'joint',reference_selector=selector)
    return result


def prepare(assets):
    ids,old,test,fit=load_identity()
    files=('runs/QARC-NEXT-007B/protocol.json','runs/QARC-NEXT-007B/evidence/cohort.jsonl.gz',
           'runs/QARC-NEXT-007B/evidence/graph.json','runs/QARC-NEXT-007B/evidence/artifact-index.json',
           'runs/QARC-NEXT-008/evidence/coco-m5-summary.json',
           'runs/QARC-NEXT-008/withdrawal.py','runs/QARC-NEXT-008/protocol.py',
           'runs/QARC-NEXT-003/diagnose.py','runs/QARC-NEXT-003/repair.py','runs/QARC-NEXT-007B/solve.py',
           'runs/QARC-NEXT-011/models.py','runs/QARC-NEXT-011/oracle.py','runs/QARC-NEXT-010/evidence/visual-run-index.json')
    used=inputs()
    for m,spec in used.items():
        for role,path in spec['score_files'].items():
            bound(assets/path,spec['score_sha256'][role])
    save(HERE/'PLAN.json',dict(baseline=BASE, scope=ROLE, outcome_space='retained-label coverage only; no predictions released',
         methods=['exact','lowest','violation','random'], random_repeats=50, random_seed=RANDOM_SEED,
         rng_namespace='coco, inherited NEXT-008 draw order independent of model and contract',
         event='own top-4 with singleton L0 <= 1 and joint L0 > 1; historically standardized cosine logistic from disjoint fit',
         epsilon=.10,tau=.20,delta=[0,1],tie='historical NEXT-008 display displacement and MID order',
         enrollment='all official COCO validation analysis groups except prior NEXT-008 M5 COCO image IDs; no performance filters at enrollment',
         label_gate='a nonempty full intersection yields unlabeled candidates only; zero full intersection ends this cohort without new annotation or performance estimates',
         previous_m5_excluded=len(old),analysis=len(test),fit=len(fit),screened=len(ids),
         screened_identity_sha256=sha256(serial(ids)).hexdigest(), models=used,
         repository_inputs={name:digest(REPO/name) for name in files}))


def git(*args):
    return subprocess.check_output(['git','-c','credential.interactive=never','-C',str(REPO),*args],timeout=40)


def frozen(ref,online):
    current=(HERE/'PLAN.json').read_bytes()
    if not ref:
        raise ValueError('specify the published freeze commit')
    if online:
        if git('remote','get-url','origin').decode().strip()!=BRANCH:
            raise ValueError('wrong independent Git remote')
        git('fetch','--no-tags','origin','main')
        head=git('rev-parse','FETCH_HEAD').decode().strip()
        git('merge-base','--is-ancestor',ref,head)
    for p in ('PLAN.json','coverage_gate.py'):
        location=(HERE/p).relative_to(REPO).as_posix()
        if git('show',f'{ref}:{location}')!=(HERE/p).read_bytes():
            raise ValueError(f'published configuration or executable differs: {p}')
    return json.loads(current)


def mask(solution, q):
    if solution is None:
        return None
    return sorted(set(q)-set(solution['removed']))


def process(assets,out,ref,online):
    begun=perf_counter()
    plan=frozen(ref,online)
    for name,stamp in plan['repository_inputs'].items():
        bound(REPO/name,stamp)
    admitted,old,test,fit=load_identity()
    if len(admitted)!=plan['screened'] or sha256(serial(admitted)).hexdigest()!=plan['screened_identity_sha256']:
        raise ValueError('cohort changed since freeze')
    records=[]
    counts=[]
    labels=[]
    for model,spec in plan['models'].items():
        ids,axis,edges,values=coco_scores(REPO,assets,model)
        if len(axis)!=174 or len(edges)!=101 or set(ids)!=test:
            raise ValueError('COCO graph or analysis identity differs')
        if set(admitted)&(fit|old):
            raise ValueError('retained cohort touches fit or old M5')
        declared={}
        for r in rows(bound(REPO/spec['archived_l0'],spec['archived_l0_sha256'])):
            if (r['k'],r['t'])!=(4,1) or any(r.get(k)!=v for k,v in spec['reference_selector'].items()):
                continue
            if r['id'] in declared or r['status']!='evaluated':
                raise ValueError('archived L0 lane duplicates or unresolved rows')
            declared[r['id']]=r
        if set(declared)!=test:
            raise ValueError('archived L0 lane incomplete')
        idx={key:i for i,key in enumerate(ids)}
        graph=ExternalGraph(dict(nodes=[dict(id=x) for x in axis],edges=[dict(parent=a,child=b) for a,b in edges]))
        raw=Dag(axis,edges)
        totals=Counter()
        tracking={d:Counter() for d in plan['delta']}
        rank=sorted(range(len(axis)),key=axis.__getitem__)
        for key in admitted:
            n=idx[key]
            score=values[n]
            q=sorted(rank,key=lambda i:-score[i])[:4]
            previous=declared[key]
            v,_=raw.enum(score,q,TAU[1])
            singly=[raw.enum(score,[a],TAU[1])[0] for a in q]
            if (q,v,singly)!=(previous['q'],previous[spec['l0_field']],previous['single']):
                save(out/'first-discrepancy.json',dict(model=model,u=short('image',key),q=q,joint=v,single=singly,field='L0'))
                raise ValueError('new direct-edge screen and cached L0 history differ')
            d=all(x in (0,1) for x in singly)
            hit=d and (v is None or v>1)
            totals.update(N=1,D=d,K=hit)
            public=dict(model=model,u=short('image',key),q=q,l0=v,single=singly,eligible=d,hidden=hit,withdrawal=[])
            if hit:
                if v is None:
                    raise ValueError('unexpected joint infeasibility inside eligible top-4')
                state=Scores(graph,score)
                for budget,c in tracking.items():
                    packet=evaluate_case(graph,state,q,key,'coco',budget)
                    p=packet['policies']
                    det={method:mask(p[method],q) for method in ('exact','lowest','violation')}
                    draws=[mask(x,q) for x in p['random']]
                    if len(draws)!=50:
                        raise ValueError('random repeats differ from frozen 50')
                    empty=not all(v is not None for v in det.values())
                    det_mask=set.intersection(*(set(x or []) for x in det.values()))
                    shared=det_mask.intersection(*(set(x or []) for x in draws))
                    candidate=sorted(axis[i] for i in shared)
                    for label in candidate:
                        labels.append(dict(u=public['u'],model=model,delta=budget,mid=label))
                    c.update(contracts=1,det_cells=len(det_mask),det_nonempty=bool(det_mask),
                        full_cells=len(shared),full_nonempty=bool(shared),random_feasible=sum(x is not None for x in draws),
                        random_empty_output=sum(x==[] for x in draws),det_output_infeasible=empty,
                        verified_roles=packet['independent']['role_assignments'],
                        verified_witnesses=packet['independent']['checked_full_witnesses'])
                    public['withdrawal'].append(dict(delta=budget,deterministic=det,random=draws,
                        deterministic_common=sorted(det_mask),full_common=sorted(shared)))
            records.append(public)
        units=[dict(delta=budget,**{k:c[k] for k in ('contracts','det_cells','det_nonempty','full_cells','full_nonempty',
                    'random_feasible','random_empty_output','det_output_infeasible','verified_roles','verified_witnesses')})
               for budget,c in sorted(tracking.items())]
        counts.append(dict(model=model,**totals,conditional_Wilson95=interval(totals['K'],totals['D']),contracts=units))
        print(model,dict(totals),units,flush=True)
    compressed=out/'screen.jsonl.gz.part'
    with compressed.open('wb') as blob, gzip.GzipFile(filename='',mode='wb',mtime=0,fileobj=blob) as stream:
        for r in records:
            stream.write((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    compressed.replace(out/'screen.jsonl.gz')
    save(out/'blind-candidates.json',dict(candidates=labels,existing_annotation_examined=False))
    result=dict(freeze=ref,config_sha256=digest(HERE/'PLAN.json'),screen_sha256=digest(out/'screen.jsonl.gz'),
                models=counts,screen_record_count=len(records),candidate_label_cells=len(labels),
                excludes_old_M5=len(old),fit_overlap=0,accessed_truth=False,
                annotation_status='review candidate frame' if labels else 'stop: empty full common masks')
    save(out/'result.json',result)
    print(f'Finished in {perf_counter()-begun:.3f}s; blind candidates {len(labels)}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--assets',required=True,type=Path)
    p.add_argument('--freeze')
    p.add_argument('--offline-replay',action='store_true',help='verify the exact previously published commit already in Git')
    p.add_argument('--out',type=Path,default=HERE/'evidence')
    a=p.parse_args()
    if a.action=='prepare':
        prepare(a.assets)
    else:
        a.out.mkdir(parents=True,exist_ok=True)
        process(a.assets,a.out,a.freeze,not a.offline_replay)
