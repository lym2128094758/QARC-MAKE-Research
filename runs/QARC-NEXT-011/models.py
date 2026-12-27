"""Independently reconstruct cohort axes, score transforms and AST logits from checked caches."""
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np
from scipy.special import expit

from io11 import BASE,SCALE,bound,e,digest,git,read,rows
from hashlib import sha256
import json

V10='QARC-NEXT-010'


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f.items())


def slices(data,ids,mids,key):
    indices=[]
    for col,names in [('ids',ids),('mids',mids)]:
        axis=data[col].tolist()
        index={key:i for i,key in enumerate(axis)}
        if len(axis)!=len(index) or len(set(names))!=len(names):
            raise ValueError(f'misaligned duplicate {col}')
        indices.append([index[x] for x in names])
    result=data[key][np.ix_(*indices)]
    if not np.isfinite(result).all():
        raise ValueError('nonfinite scores')
    return result


def graph_oid(repo,assets,common):
    base=assets/'public-rebuild-v1'
    doc=read(e(repo,'002')/'public-source.json')
    file=base/'papers/bbox_labels_600_hierarchy.json'
    raw=read(bound(file,doc['metadata'][file.name]['sha256']))
    axis=(e(repo,'002')/'mid-order.txt').read_text(encoding='utf8').splitlines()
    if common:
        missing=read(e(repo,'009')/'supervised-assets.json')['missing_mids']
        axis=sorted(set(axis)-set(missing))
    active=set(axis)
    links=set()
    pending=[raw]
    for node in pending:
        for sub in node.get('Subcategory',[]):
            a,b=node['LabelName'],sub['LabelName']
            if a in active and b in active:
                links.add((a,b))
            pending.append(sub)
    if (len(axis),len(links))!=((545,491) if common else (601,557)):
        raise ValueError('source published graph changed')
    return axis,sorted(links)


def grid(scores):
    return np.rint(np.asarray(scores)*2**40).astype(np.int64)*25


def common_scores(repo,assets):
    runs=read(e(repo,'010')/'visual-run-index.json')['runs']
    receipts={r['model']:r['calibration'] for r in runs if r['dataset']=='common'}
    local=assets/V10
    root=assets/'public-rebuild-v1'
    axis,links=graph_oid(repo,assets,True)
    paths={
        'vit':root/'predictions/vit-full/scores.npz',
        'siglip':assets/'QARC-NEXT-003/siglip-full/scores.npz',
        'oidv2':local/'resnet-old/scores.npz',
    }
    outs={}
    params=[]
    for model,location in paths.items():
        info=receipts[model]
        data=arrays(bound(location,info['sources']['analysis']))
        try:
            ids
        except NameError:
            ids=data['ids'].tolist()
            if ids!=sorted(ids) or len(ids)!=3000:
                raise ValueError('unexpected old validation axis')
            folds=np.array([info['folds'][k] for k in ids])
            simulated=np.argsort(np.random.default_rng(2027).permutation(3000))%5
            if not np.array_equal(folds,simulated):
                raise ValueError('archived fold mapping differs from fixed upstream RNG')
            fixed=slices(data,ids,axis,'cos')
        if not np.array_equal(folds,[info['folds'][k] for k in ids]):
            raise ValueError('cross-model fold mapping differs')
        if 'fold_assignment' in data and not np.array_equal(folds,data['fold_assignment']):
            raise ValueError('cached model fold keys changed')
        x=slices(data,ids,axis,'logits').astype(float)
        scores=np.empty(x.shape,float)
        independent=np.empty(x.shape,float)
        cosine_error=[]
        for f in range(5):
            tr=x[folds!=f].ravel()
            mu=fsum(tr)/len(tr)
            sd=(fsum((value-mu)**2 for value in tr)/len(tr))**.5
            val=info['calibration'][f]
            if val['fold']!=f or sd<=0 or max(abs(val['mu']-mu),abs(val['sigma']-sd))>1e-11:
                raise ValueError('held-out fold-fit stats not reproduced')
            held=x[folds==f]
            p=expit((held-mu)/sd)
            replay=expit((held-val['mu'])/val['sigma'])
            delta=float(np.max(np.abs(p-replay)))
            if delta>1e-12 or not np.array_equal(grid(p),grid(replay)):
                # Exact grid ties, if any, are diagnosed by integer discrepancy, not rounded away.
                n=int(np.count_nonzero(grid(p)!=grid(replay)))
            else:
                n=0
            scores[folds==f]=replay
            independent[folds==f]=p
            params.append(dict(model=model,fold=f,train_images=int((folds!=f).sum()),
                               eval_images=int((folds==f).sum()),mean=mu,sigma=sd,max_abs_reconstruction=delta,
                               grid_rounding_differences=n))
        if 'cos' in data:
            cos=slices(data,ids,axis,'cos').astype(float)
            affine=np.polyfit(cos.ravel(),x.ravel(),1)
            cosine_error=[float(affine[0]),float(affine[1]),float(np.max(np.abs(np.polyval(affine,cos)-x)))]
        outs[model]=dict(grid=grid(scores),reconstructed_grid=grid(independent),scores=scores,affine=cosine_error)
    return ids,axis,links,outs,fixed,params


def coco_scores(repo,assets,model):
    evidence=e(repo,'007B')
    ref=read(evidence.parent/'protocol.json')
    graph=read(bound(evidence/'graph.json',ref['graph_sha256']))
    cohort=list(rows(bound(evidence/'cohort.jsonl.gz',ref['cohort_sha256'])))
    nodes=[r['id'] for r in graph['nodes']]
    edges=[(r['parent'],r['child']) for r in graph['edges']]
    fit_ids=[r['id'] for r in cohort if r['role']=='fit']
    ids=[r['id'] for r in cohort if r['role']=='analysis']
    if len(set(fit_ids)&set(ids)) or len(set(r['group'] for r in cohort))!=len(cohort):
        raise ValueError('COCO groups cross split')
    if model=='siglip':
        local=assets/V10
        f=local/'coco-siglip-fit'
        a=local/'coco-siglip-analysis'
        fit_sha=read(f/'summary.json')['scores_sha256']
        score_sha=read(a/'summary.json')['scores_sha256']
        params=read(f/'parameters.json')
    else:
        local=assets/'QARC-NEXT-007B'
        f=local/f'{model}-fit'
        a=local/f'{model}-analysis'
        fit_sha=read(evidence/f'{model}-fit-inference.json')['scores_sha256']
        score_sha=read(evidence/f'{model}-analysis-inference.json')['scores_sha256']
        params=read(evidence/f'{model}-fit-parameters.json')
    model_index=read(e(repo,'010')/'visual-run-index.json')['runs']
    model_ref=next(row['calibration']['sources'] for row in model_index if row['dataset']=='coco' and row['model']==model)
    if model_ref!={'fit':fit_sha,'analysis':score_sha}:
        raise ValueError('COCO local summary differs from committed score fingerprints')
    x=slices(arrays(bound(f/'scores.npz',fit_sha)),fit_ids,nodes,'cos').astype(float).ravel()
    center=fsum(x)/len(x)
    spread=(fsum((v-center)**2 for v in x)/len(x))**.5
    if max(abs(center-params['center']),abs(spread-params['scale']))>1e-11:
        raise ValueError('independent COCO score calibration differs')
    z=slices(arrays(bound(a/'scores.npz',score_sha)),ids,nodes,'cos').astype(float)
    return ids,nodes,edges,grid(expit((z-params['center'])/params['scale']))


def audio_scores(repo,assets):
    pub=e(repo,'010')
    proto=read(pub.parent/'audio-freeze.json')
    manifest=pub/'audio-groups.json'
    raw=git(repo,'show',f'{BASE}:{manifest.relative_to(repo).as_posix()}')
    if (sha256(raw).hexdigest()!=proto['admitted_manifest_sha256']
        or manifest.read_bytes().replace(b'\r\n',b'\n')!=raw):
        raise ValueError('the Git admission manifest differs from the signed pre-scoring bytes')
    group=json.loads(raw)
    receipt=read(pub/'audio-score-summary.json')
    local=assets/V10/'audio-scored'
    axis=group['mids']
    indices=[group['ast_output_indices'][m] for m in axis]
    scores={}
    for role in ('fit','eval'):
        blocks=[]
        keys=[]
        batches=[r for r in receipt['batch_receipts'] if r['role']==role]
        for i,stamp in enumerate(batches):
            f=local/f'{role}-{2*i:04}.npz'
            data=arrays(bound(f,stamp['sha256']))
            if data['ids'].tolist()!=stamp['ids'] or data['scores'].shape!=(len(stamp['ids']),527):
                raise ValueError('wrong AST archive batch')
            keys+=data['ids'].tolist()
            blocks.append(data['scores'][:,indices])
        if keys!=[r['id'] for r in group[role]]:
            raise ValueError('AST subgroup axis not reproduced')
        scores[role]=np.vstack(blocks).astype(float)
    x=scores['fit'].ravel()
    moment=receipt['fit_reconstruction'][-1]
    mu=fsum(x)/len(x)
    sd=(fsum((value-mu)**2 for value in x)/len(x))**.5
    if max(abs(mu-moment['mean']),abs(sd-moment['std']))>1e-11:
        raise ValueError('AST fit reproduced moments mismatch')
    ids=[r['id'] for r in group['eval']]
    grid_scores=grid(expit((scores['eval']-moment['mean'])/moment['std']))
    return ids,axis,group['edges'],grid_scores,group
