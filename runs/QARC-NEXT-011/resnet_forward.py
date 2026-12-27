"""Re-run a blinded old-validation and independent-fit spot sample through the official MetaGraph."""
import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
import tarfile

import numpy as np
from io11 import bound,digest,dump,e,read,seeded,table


def run(repo,assets,out):
    import tensorflow as tf

    start=perf_counter()
    model='oidv2-resnet_v1_101.ckpt'
    pinned=read(e(repo,'009')/'supervised-forward.json')
    archive=bound(assets/'QARC-NEXT-009'/f'{model}.tar.gz',pinned['archive_sha256'])
    graph_assets=assets/'QARC-NEXT-009-followup/official-graph'
    with tarfile.open(archive,'r:gz') as f:
        for suffix in ('.meta','.index','.data-00000-of-00001'):
            name=model+suffix
            with f.extractfile(name) as stream:
                bound(graph_assets/name,file_digest(stream,'sha256').hexdigest())
    source=assets/'QARC-NEXT-010'
    vision=read(e(repo,'010')/'visual-input-audit.json')['supervised']
    graph=tf.Graph()
    settings=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=2)
    checks=[]
    with graph.as_default(),tf.compat.v1.Session(config=settings) as session:
        saver=tf.compat.v1.train.import_meta_graph(str(graph_assets/f'{model}.meta'),clear_devices=True)
        saver.restore(session,str(graph_assets/model))
        raw=graph.get_tensor_by_name('input_values:0')
        logits=graph.get_tensor_by_name('multi_predictions:0').op.inputs[0]
        for role,metadata,key,images in (
            ('old',e(repo,'002')/'images.csv','ImageID',assets/'public-rebuild-v1/images'),
            ('fit',e(repo,'005')/'holdout-full-validation-manifest.csv','id',assets/'QARC-NEXT-005/holdout-full/validation'),
        ):
            candidates=sorted(table(metadata),key=lambda r:seeded('official-supervision-forward',role,r[key]))[:3]
            f=source/f'resnet-{role}/scores.npz'
            with np.load(bound(f,vision[role]['sha256']),allow_pickle=False) as stored:
                ids=stored['ids'].tolist()
                values=stored['logits']
            for row in candidates:
                iid=row[key]
                image=bound(images/f'{iid}.jpg',row['sha256'])
                compared=session.run(logits,feed_dict={raw:[image.read_bytes()]})
                differential=float(np.max(np.abs(compared-values[ids.index(iid)])))
                checks.append(dict(role=role,id=iid,score_dimensions=len(compared),max_abs_error=differential))
    result=dict(wall_seconds=perf_counter()-start,device='CPU',tensorflow=tf.__version__,checks=checks,
                max_error=max(r['max_abs_error'] for r in checks))
    dump(out/'forward-supervised.json',result)
    if result['max_error']>1e-7:
        raise ValueError('official supervision forward did not replay within fixed tolerance')
    print('RAW MEDIA SPOT CHECK ResNet-101 PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.repo,a.assets,a.out)
