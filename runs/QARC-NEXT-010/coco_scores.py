"""Resume official SigLIP fit and analysis scoring with the frozen COCO-Stuff input axes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from common import RUNS,bound,checked,digest,dump,evidence,load
from score import fit_params,locked_inputs
from infer import load_engine,npz_atomic,validate_batch


def main(assets,out,ref):
    import hashlib
    import torch

    bound('visual-freeze.json',ref)
    started=perf_counter()
    proto,graph,rows=locked_inputs()
    recipe_source=checked(RUNS/'QARC-NEXT-006/protocol.json',proto['next006_protocol_sha256'])
    recipe=load(recipe_source)['inference']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise RuntimeError('required CUDA SigLIP provider is unavailable')
    torch.cuda.reset_peak_memory_stats()
    mids=[n['id'] for n in graph['nodes']]
    prompts=[n['prompt_name'] for n in graph['nodes']]
    root=assets/'QARC-NEXT-007B/media/jpg'
    ident=dict(freeze=ref,graph=proto['graph_sha256'],cohort=proto['cohort_sha256'],
               weights=recipe['siglip_files']['model.safetensors']['sha256'],preprocessing_recipe=digest(recipe_source))

    def decode(r):
        key=r['id']
        if len(key)!=12 or not key.isascii() or not key.isdecimal():
            raise ValueError('invalid COCO image key')
        raw=(root/f'{key}.jpg').read_bytes()
        if len(raw)!=r['photo_bytes'] or hashlib.sha256(raw).hexdigest()!=r['sha256']:
            raise ValueError(f'image bytes differ: {key}')
        with Image.open(BytesIO(raw)) as im:
            return im.convert('RGB')

    with torch.inference_mode(),ThreadPoolExecutor(max_workers=3) as pool:
        encode,official,scale,bias,engine=load_engine(assets,recipe,'siglip',prompts,'cuda')
        for role in ('fit','analysis'):
            begin=perf_counter()
            scoped=[r for r in rows if r['role']==role]
            store=out/f'coco-siglip-{role}'
            store.mkdir(exist_ok=True)
            arrays=[]
            first_receipt=None
            receipts=[]
            for i in range(0,len(scoped),16):
                block=scoped[i:i+16]
                ids=[r['id'] for r in block]
                path=store/f'{i:04}.npz'
                meta=path.with_suffix('.json')
                if meta.exists():
                    rec=load(meta)
                    if rec['identity']!=ident:
                        raise ValueError('existing COCO batch fails scope binding')
                    with np.load(checked(path,rec['sha256']),allow_pickle=False) as a:
                        cos,logits=a['cos'],a['logits']
                        if a['ids'].tolist()!=ids or a['mids'].tolist()!=mids:
                            raise ValueError('existing COCO batch axes differ')
                else:
                    imgs=list(pool.map(decode,block))
                    cos=encode(imgs)
                    logits=cos*scale+bias
                    smoke=None
                    if i==0:
                        single=np.concatenate([encode([im]) for im in imgs])
                        smoke=dict(batch_cosine_max_abs=float(np.max(np.abs(cos-single))),
                            official_logits_max_abs=official(imgs,cos))
                        if smoke['batch_cosine_max_abs']>1e-4 or smoke['official_logits_max_abs']>1e-4:
                            raise ValueError(f'SigLIP native parity failed: {smoke}')
                    npz_atomic(path,ids=ids,mids=mids,cos=cos,logits=logits)
                    rec=dict(identity=ident,sha256=digest(path),smoke=smoke)
                    dump(meta,rec)
                validate_batch(cos,logits,scale,bias,(len(block),len(mids)))
                if i==0:
                    first_receipt=rec['smoke']
                arrays.append(cos)
                receipts.append(rec['sha256'])
                if i%512==0 or i+16>=len(scoped):
                    print(role,min(i+16,len(scoped)),len(scoped),flush=True)
            cos=np.concatenate(arrays)
            path=store/'scores.npz'
            ids=[r['id'] for r in scoped]
            npz_atomic(path,ids=ids,mids=mids,cos=cos,logits=cos*scale+bias)
            if role=='fit':
                dump(store/'parameters.json',fit_params(cos,ids,mids,'siglip',digest(path),digest(recipe_source)))
            dump(store/'summary.json',dict(identity=ident,engine=engine,shape=list(cos.shape),scores_sha256=digest(path),
                checks=first_receipt,batch_sha256=receipts,role=role,wall_seconds=perf_counter()-begin,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    print('Wall seconds',perf_counter()-started,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--freeze',required=True)
    args=p.parse_args()
    main(args.assets,args.out,args.freeze)
