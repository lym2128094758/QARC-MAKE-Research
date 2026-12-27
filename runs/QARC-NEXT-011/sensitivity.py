"""Diagnostic re-expression on the same saved scores, queries, and registered budgets."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from io11 import SCALE,TAU,T,bound,csv_out,dump,e,read
from models import arrays,common_scores,graph_oid,grid,slices
from oracle import Dag


def run(repo,assets,out):
    started=perf_counter()
    ids,mids,edges,maps,fixed,params=common_scores(repo,assets)
    dag=Dag(mids,edges)
    nodes601,full_edges=graph_oid(repo,assets,False)
    full=Dag(nodes601,full_edges)
    both={name:i for i,name in enumerate(nodes601)}
    convert=[both[name] for name in mids]
    fixed_q=np.lexsort((np.broadcast_to(np.arange(len(mids)),fixed.shape),-fixed),axis=1)[:,:4]
    summary=[]
    pu=e(repo,'010')
    old=assets/'public-rebuild-v1'
    source={'vit':(old/'predictions/vit-full/scores.npz',
            read(e(repo,'003')/'full-inputs.json')['inputs']['predictions/vit-full/scores.npz']),
            'siglip':(assets/'QARC-NEXT-003/siglip-full/scores.npz',
            read(e(repo,'003')/'siglip-full-summary.json')['npz_sha256'])}
    for model,m in maps.items():
        a,h=source.get(model,(assets/'QARC-NEXT-010/resnet-old/scores.npz',
                     read(pu/'visual-input-audit.json')['supervised']['old']['sha256']))
        data=arrays(bound(a,h))
        raw=slices(data,ids,mids,'logits').astype(float)
        official=grid(expit(raw))
        official_max=dag.background_gaps(official)[0]
        standard_max=dag.background_gaps(m['grid'])[0]
        extra=None
        if model in source:
            whole=slices(data,ids,nodes601,'logits').astype(float)
            all_scores=np.empty_like(whole)
            assign=data['fold_assignment']
            archived=next(r['calibration']['calibration'] for r in read(pu/'visual-run-index.json')['runs']
                          if r['dataset']=='common' and r['model']==model)
            for s in archived:
                f=s['fold']
                all_scores[assign==f]=expit((whole[assign==f]-s['mu'])/s['sigma'])
            all_grid=grid(all_scores)
            if not np.array_equal(all_grid[:,convert],m['grid']):
                raise ValueError('graph sensitivity did not hold shared-node scores exactly fixed')
            extra=full.background_gaps(all_grid)[0]
            if np.any(extra<standard_max):
                raise ValueError('uncontracted supergraph weakened a retained background path')
        for t,tau in enumerate(TAU):
            original=standard_max<=2*tau
            new=official_max<=2*tau
            hit=0
            for i in np.flatnonzero(new):
                joint,_=dag.enum(official[i],fixed_q[i].tolist(),tau)
                hit+=joint is None or joint>1
            summary.append(dict(model=model,tau=T[t],N=len(ids),score_recipe='native sigmoid of frozen logits',
                            D=int(new.sum()),K=hit,locked_recipe_D=int(original.sum()),
                            common_D=int((new&original).sum()),native_only_D=int((new&~original).sum()),
                            locked_only_D=int((original&~new).sum()),
                            full_graph_same_545_fitted_mapping_D=int((extra<=2*tau).sum()) if extra is not None else None))
    dump(out/'frozen-score-sensitivity.json',dict(rows=summary,scope='diagnostic only; no refitting, ranking changes, threshold search, or endpoint replacement',
         graph_contrast='Apply the unchanged 545-fit moments to all existing 601 columns and hold all 545 shared values exactly fixed.',
         model_contrast='Apply only the previously documented native sigmoid to saved raw logits; keep the fixed ViT query and original tau unchanged.',
         seconds=perf_counter()-started))
    csv_out(out/'frozen-score-sensitivity.csv',summary)
    print('Locked diagnostic supports: 9 score-scale rows and 6 paired graph-size rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.repo,a.assets,a.out)
