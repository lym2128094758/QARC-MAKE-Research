"""Expand only previously permitted public validation ResNet-101 score cohorts."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from common import checked,digest,dump,evidence,load,read_csv

PREFIX='oidv2-resnet_v1_101.ckpt'


def main(assets, out, cohorts):
    import tensorflow as tf

    start=perf_counter()
    original=assets/'QARC-NEXT-009'
    next009=load(evidence('009')/'supervised-forward.json')
    checked(original/(PREFIX+'.tar.gz'),next009['archive_sha256'])
    archive_hash=next009['archive_sha256']
    graph_root=assets/'QARC-NEXT-009-followup/official-graph'
    import tarfile
    with tarfile.open(original/(PREFIX+'.tar.gz'),'r:gz') as stream:
        for suffix in ('.meta','.index','.data-00000-of-00001'):
            name=PREFIX+suffix
            import hashlib
            with stream.extractfile(name) as file:
                expected=hashlib.file_digest(file,'sha256').hexdigest()
            checked(graph_root/name,expected)
    previous=load(evidence('009-followup')/'supervised-logits-receipt.json')
    old_archive=checked(assets/'QARC-NEXT-009-followup/supervised-100-logits.npz',previous['logits_sha256'])
    with np.load(old_archive,allow_pickle=False) as data:
        mids=data['mids']
        cache=dict(zip(data['ids'].tolist(),data['logits'],strict=True))
    if len(cache)!=100 or len(mids)!=5000:
        raise ValueError('unknown preflight axis')
    published=checked(original/'oidv2-mids.txt',next009['axis_sha256'])
    if published.read_text().splitlines()!=mids.tolist():
        raise ValueError('source model MID order differs')
    old_source=evidence('002')/'images.csv'
    fit_source=evidence('005')/'holdout-full-validation-manifest.csv'
    old=[(r['ImageID'],r['sha256'],assets/'public-rebuild-v1/images'/f"{r['ImageID']}.jpg")
         for r in read_csv(old_source)]
    fit_pixels=assets/'QARC-NEXT-005/holdout-full/validation'
    fit=[(r['id'],r['sha256'],fit_pixels/f"{r['id']}.jpg") for r in read_csv(fit_source)]
    cohorts_requested={'old':(old,old_source,cache),'fit':(fit,fit_source,{})}
    if len(old)!=3000 or len(fit)!=1000 or {x[0] for x in old}&{x[0] for x in fit}:
        raise ValueError('unexpected validation split')
    graph=tf.Graph()
    config=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,
                                     inter_op_parallelism_threads=2)
    with graph.as_default(),tf.compat.v1.Session(config=config) as session:
        control=tf.compat.v1.train.import_meta_graph(str(graph_root/(PREFIX+'.meta')),clear_devices=True)
        control.restore(session,str(graph_root/PREFIX))
        image=graph.get_tensor_by_name('input_values:0')
        logits=graph.get_tensor_by_name('multi_predictions:0').op.inputs[0]
        for cohort in cohorts:
            scoped, source, reuse=cohorts_requested[cohort]
            role=out/f'resnet-{cohort}'
            role.mkdir(exist_ok=True)
            key=dict(model_sha256=archive_hash,axis_sha256=next009['axis_sha256'],
                     manifest_sha256=digest(source),cached_initial_logits_sha256=previous['logits_sha256'] if reuse else None)
            begin=perf_counter()
            ordered=sorted(scoped)
            parts=[]
            batches=[]
            computed=0
            for i in range(0,len(ordered),100):
                block=ordered[i:i+100]
                path=role/f'{i:04}.npz'
                info=path.with_suffix('.json')
                ids=[r[0] for r in block]
                if info.exists():
                    receipt=load(info)
                    if receipt['identity']!=key:
                        raise ValueError('incompatible prior batch')
                    with np.load(checked(path,receipt['sha256']),allow_pickle=False) as data:
                        if data['ids'].tolist()!=ids:
                            raise ValueError('incompatible batch row key')
                        values=data['logits']
                else:
                    values=[]
                    for ident,sha,pixel in block:
                        checked(pixel,sha)
                        if ident in reuse:
                            value=reuse[ident]
                        else:
                            value=session.run(logits,feed_dict={image:[pixel.read_bytes()]})
                            computed+=1
                        if value.shape!=(5000,) or not np.isfinite(value).all():
                            raise ValueError(f'bad output {ident}')
                        values.append(value)
                    values=np.stack(values)
                    temp=path.with_suffix('.part')
                    with temp.open('wb') as stream:
                        np.savez_compressed(stream,ids=ids,logits=values)
                    temp.replace(path)
                    receipt=dict(identity=key,sha256=digest(path),images=len(block))
                    dump(info,receipt)
                parts.append(values)
                batches.append(receipt['sha256'])
                if (i//100)%5==4 or i+100>=len(ordered):
                    print(cohort,min(i+100,len(ordered)),len(ordered),flush=True)
            matrix=np.concatenate(parts)
            result=role/'scores.npz'
            with result.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream,ids=[r[0] for r in ordered],mids=mids,logits=matrix)
            result.with_suffix('.part').replace(result)
            dump(role/'summary.json',dict(identity=key,shape=list(matrix.shape),sha256=digest(result),
                 batch_sha256=batches,preflight_rows_available=len(reuse),forward_this_invocation=computed,
                 seconds=perf_counter()-begin,tf_version=tf.__version__,device='CPU'))
    print('Wall seconds',perf_counter()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cohorts',nargs='+',choices=('old','fit'),default=('old','fit'))
    args=p.parse_args()
    main(args.assets,args.out,args.cohorts)
