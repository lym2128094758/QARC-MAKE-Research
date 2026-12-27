"""Controlled blur and noise on the official COCO validation JPEGs; no new corpus."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image,ImageFilter
from scipy.special import expit

from common import RUNS,bound,checked,digest,dump,evidence,load,write_csv
from coverage import rate_fields
from diagnose import SCALE,TAUS,Scores
from infer import load_engine,npz_atomic
from score import locked_inputs
from secondary import write_rows
from visual import graph_data,raw_enum
from reanalyse import EdgeBoxes


def run(assets,local,ref,device):
    import torch

    bound('secondary-freeze.json',ref)
    begin=perf_counter()
    proto,desc,manifest=locked_inputs()
    mids=[n['id'] for n in desc['nodes']]
    names=[n['prompt_name'] for n in desc['nodes']]
    graph=graph_data(mids,[(e['parent'],e['child']) for e in desc['edges']])
    boxes=EdgeBoxes(graph.n,list(zip(graph.ep.tolist(),graph.ec.tolist(),strict=True)))
    manifest=[r for r in manifest if r['role']=='analysis']
    ids=[r['id'] for r in manifest]
    params=load(evidence('007B')/'vit-fit-parameters.json')
    mu,sd=params['center'],params['scale']
    previous=load(evidence('007B')/'vit-analysis-inference.json')
    path=checked(assets/'QARC-NEXT-007B/vit-analysis/scores.npz',previous['scores_sha256'])
    with np.load(path,allow_pickle=False) as f:
        base=f['cos']
        if f['ids'].tolist()!=ids or f['mids'].tolist()!=mids:
            raise ValueError('unexpected clean COCO axes')
    pix=assets/'QARC-NEXT-007B/media/jpg'
    recipe=dict(load(RUNS/'QARC-NEXT-006/protocol.json')['inference'],clip_fp32_recovery=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    target=local/'m6'
    target.mkdir(exist_ok=True)
    fold=lambda cos:np.rint(np.ldexp(expit((cos.astype(float)-mu)/sd),40)).astype(np.int64)*25
    fixed=np.lexsort((np.broadcast_to(graph.lex,base.shape),-fold(base)),axis=1)[:,:4]
    batch_size=8
    with torch.inference_mode(),ThreadPoolExecutor(max_workers=3) as pool:
        # The legacy engine imports NEXT-002's score module by bare name.
        previous_score=sys.modules.pop('score',None)
        try:
            encode,_,scale,bias,engine=load_engine(assets,recipe,'vit',names,device)
        finally:
            if previous_score is not None:
                sys.modules['score']=previous_score
        payloads={}
        receipts={}
        for arm in ('noise','blur'):
            def image(record):
                key=record['id']
                raw=(pix/f'{key}.jpg').read_bytes()
                if sha256(raw).hexdigest()!=record['sha256']:
                    raise ValueError(f'bad source media {key}')
                with Image.open(BytesIO(raw)) as f:
                    rgb=f.convert('RGB')
                if arm=='blur':
                    return rgb.filter(ImageFilter.GaussianBlur(1.6))
                rng=np.random.default_rng(int.from_bytes(sha256(f'qarc-next010-noise-20261227:{key}'.encode()).digest()[:8],'big'))
                pixels=np.asarray(rgb)
                perturbed=np.clip(np.rint(pixels+rng.normal(0.,8.,pixels.shape)),0,255).astype(np.uint8)
                return Image.fromarray(perturbed)
            data=[]
            stamps=[]
            started=perf_counter()
            for i in range(0,len(ids),batch_size):
                store=target/f'{arm}-{i:04}.npz'
                meta=store.with_suffix('.json')
                block=manifest[i:i+batch_size]
                keys=[r['id'] for r in block]
                if meta.exists():
                    rec=load(meta)
                    if rec['freeze']!=ref:
                        raise ValueError('mismatched perturbation scope')
                    with np.load(checked(store,rec['sha256']),allow_pickle=False) as f:
                        if f['ids'].tolist()!=keys:
                            raise ValueError('bad checkpoint image axis')
                        cos=f['cos']
                else:
                    images=list(pool.map(image,block))
                    cos=encode(images)
                    if cos.shape!=(len(keys),len(mids)) or not np.isfinite(cos).all():
                        raise ValueError('unexpected ViT cosine')
                    if i==0:
                        singles=np.concatenate([encode([im]) for im in images])
                        if float(np.abs(cos-singles).max())>1e-4:
                            raise ValueError('perturbed image batch sanity check failed')
                    npz_atomic(store,ids=keys,cos=cos)
                    rec=dict(freeze=ref,sha256=digest(store),device=device)
                    dump(meta,rec)
                data.append(cos)
                stamps.append(rec['sha256'])
                if i%1000==0 or i+batch_size>=len(ids):
                    print(arm,min(i+batch_size,len(ids)),len(ids),flush=True)
            payloads[arm]=np.concatenate(data)
            receipts[arm]=dict(seconds=perf_counter()-started,batch_sha256=stamps)
    rows=[]
    clean={}
    for arm,cos in [('clean',base),*payloads.items()]:
        grid=fold(cos)
        own=np.lexsort((np.broadcast_to(graph.lex,base.shape),-grid),axis=1)[:,:4]
        for j,key in enumerate(ids):
            state=Scores(graph,grid[j])
            for track,q in [('fixed_clean',fixed[j].tolist()),('own',own[j].tolist())]:
                tau=TAUS[1]
                obj,edits=state.l0(q,tau)
                single=state.singletons(q,tau,False)
                if j<16:
                    val,opts=raw_enum(state.s,q,tau,graph,boxes.layers)
                    if val!=obj or (opts and tuple(edits) not in opts):
                        raise ValueError('controlled perturbation exact oracle mismatch')
                d=all(v in (0,1) for v in single)
                k=d and (obj is None or obj>1)
                rows.append(dict(arm=arm,id=key,track=track,q=q,joint=obj,edits=edits,single=single,D=d,K=k,
                           exact_query_overlap=len(set(q)&set(fixed[j]))))
                if arm=='clean':
                    clean[key,track]=d,k
    if (sum(d for (key,track),(d,k) in clean.items() if track=='own'),
        sum(k for (key,track),(d,k) in clean.items() if track=='own'))!=(3833,91):
        raise ValueError('unexpected archived clean baseline')
    table=[]
    rng=np.random.default_rng(20261227)
    for arm in ('noise','blur'):
        for track in ('fixed_clean','own'):
            batch=[r for r in rows if r['arm']==arm and r['track']==track]
            common=np.array([int(r['K'])-int(clean[r['id'],track][1]) for r in batch if r['D'] and clean[r['id'],track][0]])
            ci=np.quantile([common[rng.integers(0,len(common),len(common))].mean() for _ in range(2000)],[.025,.975])
            table.append(dict(perturbation=arm,query=track,**rate_fields(len(batch),sum(r['D'] for r in batch),sum(r['K'] for r in batch)),
                  common_D=len(common),paired_delta=float(common.mean()),paired_CI_low=float(ci[0]),paired_CI_high=float(ci[1]),
                  query_exact_match=sum(r['exact_query_overlap']==4 for r in batch),input_result='fixed clean COCO mapping',
                  joint_feasible_singleton_infeasible=sum(r['joint'] is not None and None in r['single'] for r in batch)))
    actual=target/'rows.jsonl.gz'
    write_rows(actual,rows)
    dump(target/'summary.json',dict(freeze=ref,rows=table,receipts=receipts,media_variants=2*len(ids),engine=engine,
        raw_sha256=digest(actual),device=device,rows_total=len(rows),raw_edge_audits=16*6,
        cuda_peak_memory=torch.cuda.max_memory_allocated() if device=='cuda' else None,
        wall_seconds=perf_counter()-begin))
    print('M6 real-image perturbation variants',2*len(ids),'wall',perf_counter()-begin,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    args=p.parse_args()
    run(args.assets,args.out,args.freeze,args.device)
