"""Run the shared-axis calibration and direct-edge oracle on already inspected images."""
import argparse
from pathlib import Path
import math
import sys
from time import perf_counter

import numpy as np

RUN = Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parent/'QARC-NEXT-009'))
from audit_common import digest, dump, evidence, load, oi_taxonomy, reachability, smoke_manifest

SOURCES = {
    'vit': ('public-rebuild-v1/predictions/vit-full/scores.npz', 'c0cabb52a97d8db18009de05bf4967d4fff337e4d56e7df280c8df75b0b75828'),
    'siglip': ('QARC-NEXT-003/siglip-full/scores.npz', 'ddec8e8de442435ca00f618c6e095fea7896486059beeca471940d5ff81a2757'),
}
SOURCE_BASE = 'QARC-NEXT-009'
NEW_BASE = RUN.name


def export_logits(assets, out):
    import tensorflow as tf

    started = perf_counter()
    target = assets/SOURCE_BASE
    previous = load(evidence('009')/'supervised-forward.json')
    native = target/'oidv2-old-100-native.npz'
    if digest(native) != previous['locally_saved_scores_sha256']:
        raise ValueError('cached supervision scores changed')
    prefix = 'oidv2-resnet_v1_101.ckpt'
    # Reuse the prevalidated archive and extract into a new directory for this receipt.
    import tarfile
    source_archive = target/(prefix+'.tar.gz')
    scratch = assets/NEW_BASE/'official-graph'
    if digest(source_archive) != previous['archive_sha256']:
        raise ValueError('official MetaGraph source changed')
    scratch.mkdir(exist_ok=True)
    members_needed = {prefix+s for s in ('.meta','.index','.data-00000-of-00001')}
    with tarfile.open(source_archive,'r:gz') as archive:
        members = [m for m in archive.getmembers() if m.name in members_needed and m.isfile()]
        if len(members)!=3 or {m.name for m in members}!=members_needed:
            raise ValueError('unexpected graph archive layout')
        archive.extractall(scratch,members=members,filter='data')
    with np.load(native,allow_pickle=False) as file:
        ids,mids,native_values = (file[key] for key in ('ids','mids','scores'))
    cohort = list(smoke_manifest(assets))
    if ids.tolist()!=[row[0] for row in cohort]:
        raise ValueError('supervised old-cohort parity failed')
    graph = tf.Graph()
    cfg = tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,
                                   inter_op_parallelism_threads=2)
    rows = []
    max_error=0.
    infer = perf_counter()
    with graph.as_default(),tf.compat.v1.Session(config=cfg) as session:
        saver = tf.compat.v1.train.import_meta_graph(str(scratch/(prefix+'.meta')),clear_devices=True)
        saver.restore(session,str(scratch/prefix))
        raw = graph.get_tensor_by_name('input_values:0')
        probability = graph.get_tensor_by_name('multi_predictions:0')
        if probability.op.type != 'Sigmoid' or len(probability.op.inputs)!=1:
            raise ValueError('official output is not a single sigmoid node')
        logits = probability.op.inputs[0]
        for i, (key,path, _) in enumerate(cohort):
            logged,forward = session.run((logits,probability),feed_dict={raw:[path.read_bytes()]})
            if logged.shape!=(5000,) or not np.isfinite(logged).all():
                raise ValueError(f'bad upstream logits for {key}')
            rows.append(logged)
            max_error=max(max_error,float(np.abs(forward-native_values[i]).max()))
    if max_error != 0:
        raise ValueError(f'forward no longer matches cached published probabilities: {max_error}')
    dest=assets/NEW_BASE/'supervised-100-logits.npz'
    np.savez_compressed(dest,ids=ids,mids=mids,logits=np.stack(rows))
    dump(out/'supervised-logits-receipt.json',dict(archive_sha256=digest(source_archive),old_probs_sha256=digest(native),
        logits_sha256=digest(dest),tensor=logits.name,provider='CPU',tf=tf.__version__,shape=[100,5000],
        source_probability_max_abs_error=max_error,wall_seconds=perf_counter()-started,
        restore_and_forward_seconds=perf_counter()-infer))
    print('Official logits exported for 100 samples, exact agreement with all cached sigmoid outputs.')


def select(path, expected, ids, mids):
    if digest(path)!=expected:
        raise ValueError(f'unexpected score file SHA-256: {path}')
    with np.load(path,allow_pickle=False) as obj:
        axes = [{v:i for i,v in enumerate(obj[k].tolist())} for k in ('ids','mids')]
        if any(len(axis)!=len(obj[k]) for axis,k in zip(axes,('ids','mids'),strict=True)):
            raise ValueError('duplicate key on stored axes')
        ii,jj = np.ix_([axes[0][i] for i in ids],[axes[1][j] for j in mids])
        return {key:obj[key][ii,jj] for key in ('logits','cos') if key in obj}, (
            obj['fold_assignment'][ii.ravel()] if 'fold_assignment' in obj else None)


def fit(logits, folds):
    from scipy.special import expit

    result = np.empty(logits.shape,np.float64)
    params=[]
    for fold in range(5):
        evaluate=folds==fold
        data=logits[~evaluate].astype(np.float64).ravel()
        mean=float(np.mean(data,dtype=np.float64))
        scale=float(np.std(data,dtype=np.float64,ddof=0))
        scalar=data.tolist()
        ref_mean=math.fsum(scalar)/len(scalar)
        ref_scale=math.sqrt(math.fsum((x-ref_mean)**2 for x in scalar)/len(scalar))
        if not 0<scale or not np.any(evaluate):
            raise ValueError('empty fold or flat fitting scale')
        holdout=logits[evaluate].astype(np.float64)
        result[evaluate]=expit((holdout-mean)/scale)
        reconstruction=np.array([1/(1+math.exp(-float((x-ref_mean)/ref_scale))) for x in holdout.ravel()])
        delta=float(np.max(np.abs(result[evaluate].ravel()-reconstruction)))
        if delta>1e-12:
            raise ValueError(f'fold {fold} failed independent scalar reconstruction')
        params.append(dict(fold=fold,mean=mean,population_sd=scale,fit_rows=int((~evaluate).sum()),
                           validation_rows=int(evaluate.sum()),binary64_max_abs_reconstruction=delta))
    return result,params


def oracle(score, q, tau, layers, scale, eps):
    """Independent direct-edge feasibility for all subsets of released anchors."""
    from itertools import combinations

    subsets=[set(group) for count in range(len(q)+1) for group in combinations(q,count)]
    low = np.repeat(np.maximum(0,score-tau)[None,:],len(subsets),axis=0)
    high = np.repeat(np.minimum(scale,score+tau)[None,:],len(subsets),axis=0)
    for i,released in enumerate(subsets):
        if released:
            low[i,list(released)],high[i,list(released)]=0,scale
        pinned=list(set(q)-released)
        low[i,pinned]=high[i,pinned]=score[pinned]
    for a,b in layers:
        np.minimum.at(high,(slice(None),b),high[:,a]+eps)
    feasible = np.all(high>=low,axis=1)
    winning=[]
    for i, flag in enumerate(feasible):
        if not flag:
            continue
        if winning and len(subsets[i])!=len(subsets[winning[0]]):
            break
        if set(np.flatnonzero(high[i,list(q)]!=score[list(q)])) != {j for j,v in enumerate(q) if v in subsets[i]}:
            raise ArithmeticError('unexpected edit set for minimal enumerated subset')
        winning.append(i)
    return ([sorted(subsets[i]) for i in winning],high[winning[0]] if winning else None)


def graph_scope(known_axis, all_edges, common):
    full,_=reachability(known_axis,all_edges)
    reduced_links=[(a,b) for a,b in all_edges if a in common and b in common]
    reduced,topology=reachability(common,reduced_links)
    if (len(common),len(reduced_links))!=(545,491):
        raise ValueError('common graph changed')
    shared=set(common)
    lost=sorted((a,b) for a in common for b in (full[a]&shared)-reduced[a])
    if any(not reduced[a]<=full[a] for a in common):
        raise ValueError('induced graph created reachability')
    topology.update(shared_pairs_reachable_on_full_axis=sum(len(full[a]&shared) for a in common),
                    shared_pairs_reachable_on_reduced_axis=sum(map(len,reduced.values())),
                    reachability_lost_with_missing_intermediate_mids=len(lost),
                    lost_reachability_examples=lost[:12])
    return reduced_links,topology


def compare(assets,out):
    started=perf_counter()
    sys.path.insert(0,str(RUN.parent/'QARC-NEXT-003'))
    sys.path.insert(0,str(RUN.parent/'QARC-NEXT-007B'))
    from diagnose import EPS, SCALE, TAUS, Scores
    from reanalyse import EdgeBoxes
    from repair import project
    from solve import ExternalGraph
    from verify_saved import certified_projection

    known_axis,all_edges=oi_taxonomy(assets)
    asset_config = load(evidence('009')/'supervised-assets.json')
    common=sorted(set(known_axis)-set(asset_config['missing_mids']))
    edges,topology=graph_scope(known_axis,all_edges,common)
    ids=[r['id'] for r in load(evidence('009')/'supervised-forward.json')['source_hashes']]
    if len(ids)!=100 or len(set(ids))!=100:
        raise ValueError('cached old cohort changed')
    scores,receipts={},{}
    fold_keys = None
    for model, (path, expected) in SOURCES.items():
        scores[model], keys=select(assets/path,expected,ids,common)
        receipts[model] = expected
        if fold_keys is not None and not np.array_equal(fold_keys,keys):
            raise ValueError('input fold mapping changed across models')
        fold_keys = keys
    sup=load(out/'supervised-logits-receipt.json')
    scores['oidv2'], _=select(assets/NEW_BASE/'supervised-100-logits.npz',sup['logits_sha256'],ids,common)
    receipts['oidv2']=sup['logits_sha256']
    model_fits={}
    tensors={}
    graph=ExternalGraph(dict(nodes=[dict(id=mid) for mid in common],
                             edges=[dict(parent=a,child=b) for a,b in edges]))
    topology.update(weak_components=graph.topology['weak_components'],isolated=graph.topology['isolated'])
    edgeboxes=EdgeBoxes(graph.n, list(zip(graph.ep.tolist(),graph.ec.tolist(),strict=True)))
    layers=edgeboxes.layers
    ref_size=16
    for model, entries in scores.items():
        matrix, params=fit(entries['logits'],fold_keys)
        rounded=np.rint(np.ldexp(matrix,40)).astype(np.int64)*25
        model_fits[model]=dict(folds=params, max_score_lattice_error=float(np.abs(matrix-rounded/SCALE).max()))
        tensors[model]=rounded

    preflight=[]
    errors=[]
    for i,key in enumerate(ids):
        q=np.lexsort((graph.lex,-scores['vit']['cos'][i]))[:4].tolist()
        for model,tensor in tensors.items():
            state=Scores(graph,tensor[i])
            for t,tau in enumerate(TAUS):
                count,matched=state.l0(q,tau)
                allowed,witness=oracle(state.s,q,tau,layers,SCALE,EPS)
                valid=((count is None and not allowed) or
                       (bool(allowed) and count==len(allowed[0]) and sorted(matched) in allowed and
                        np.all(witness[graph.ec]-witness[graph.ep]<=EPS)))
                row=dict(id=key,model=model,tau_index=t,query_mids=[common[j] for j in q],
                         matching_edit_count=count,optimal_sets=len(allowed),
                         matching_edits=[common[j] for j in matched],lp_checked=False,pass_l0=bool(valid))
                if i<ref_size:
                    p=project(state,q,tau)
                    certified_projection(state,q,tau,p)
                    obj,residual=edgeboxes.lp(state.s,q,tau)
                    ok=(obj is None and p['status']=='infeasible') or (obj is not None and
                        'lower' in p and p['lower']/SCALE-1e-8<=obj<=p['upper']/SCALE+1e-8 and residual<=1e-8)
                    row.update(lp_checked=True,lp_pass=bool(ok),lp_full_obj=obj,lp_full_residual=residual)
                    valid=valid and ok
                preflight.append(row)
                if not valid:
                    errors.append(row)
    dump(out/'vision-oracle-cases.json',preflight)
    elapsed=perf_counter()-started
    dump(out/'vision-common-axis.json',dict(cohort='100 old exploratory image IDs, no hidden rates computed',
        topology=topology,models=model_fits,input_sha256=receipts,
        fold_map={i:int(f) for i,f in zip(ids,fold_keys,strict=True)},l0_oracle_cases=len(preflight),
        l0_tied_cases=sum(r['optimal_sets']>1 for r in preflight),
        l1_full_graph_cases=sum(r['lp_checked'] for r in preflight),failures=len(errors),
        elapsed_seconds=elapsed))
    if errors:
        raise ArithmeticError(f'{len(errors)} engineering parity failures')
    print(f'{len(preflight)} L0 exact matching checks, {sum(r["lp_checked"] for r in preflight)} certified/full L1 checks in {elapsed:.2f}s')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('assets','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--export-logits',action='store_true')
    args=parser.parse_args()
    if args.export_logits:
        export_logits(args.assets,args.out)
    else:
        compare(args.assets,args.out)
