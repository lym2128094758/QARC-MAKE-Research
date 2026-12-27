"""Spot-check official raw-media frontends on authorized non-frozen inputs."""
import argparse
from hashlib import sha256
from io import BytesIO
from math import gcd
from pathlib import Path
import sys
from time import perf_counter
import wave

import numpy as np

from io11 import bound,digest,dump,e,git,read,rows,seeded,table
from models import arrays,graph_oid

AUDIO_TOL=1e-4
COS_TOL=1e-4
VISION_LOGIT_TOL=.01


def audio(repo,assets,evidence):
    import torch
    from scipy.signal import resample_poly

    sys.path.insert(0,str(assets/'QARC-NEXT-003/packages'))
    sys.path.insert(0,str(assets/'QARC-NEXT-005/overlay'))
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification

    torch.set_num_threads(3)
    pub=e(repo,'010')
    release=read(e(repo,'005').parent/'protocol.json')['input_sha256']
    official=assets/'QARC-NEXT-004/external/ast'
    for file,key in [('config.json','ast_config'),('preprocessor_config.json','ast_processor'),('model.safetensors','ast_model')]:
        bound(official/file,release[key])
    raw=assets/'QARC-NEXT-010'
    source=read(raw/'audio-admitted-local.json')
    bound(raw/'audio-admitted-local.json',read(pub.parent/'audio-freeze.json')['admitted_manifest_sha256'])
    receipt=read(pub/'audio-score-summary.json')
    ids={r['id'] for r in read(evidence/'audio-positive-audit.json')['events']}
    ids.update(sorted({r['id'] for r in source['eval']}-ids,key=seeded)[:3])
    needed={r['id']:r for r in source['eval']}
    processor=AutoFeatureExtractor.from_pretrained(official,local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(official,local_files_only=True,use_safetensors=True).eval()
    compared=[]
    batches=[r for r in receipt['batch_receipts'] if r['role']=='eval']
    for i,b in enumerate(batches):
        if not ids.intersection(b['ids']):
            continue
        cache=arrays(bound(raw/'audio-scored'/f'eval-{i*2:04}.npz',b['sha256']))
        signals=[]
        for key in b['ids']:
            with wave.open(str(bound(raw/'audio-media'/f'{key}.wav',needed[key]['sha256'])),'rb') as f:
                rate=f.getframerate()
                pcm=f.readframes(f.getnframes())
            if sha256(pcm).hexdigest()!=needed[key]['pcm_sha256']:
                raise ValueError('source signal differs from locked admission')
            div=gcd(rate,16000)
            signals.append(resample_poly(np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768,
                                         16000//div,rate//div).astype(np.float32))
        with torch.inference_mode():
            actual=model(**processor(signals,sampling_rate=16000,return_tensors='pt')).logits.detach().cpu().numpy()
        for j,key in enumerate(b['ids']):
            maximum=float(np.abs(actual[j]-cache['scores'][j]).max())
            compared.append(dict(id=key,target=key in ids,max_abs_error=maximum,output_dim=527))
            if maximum>AUDIO_TOL:
                dump(evidence/'forward-audio-failure.json',compared)
                raise ValueError(f'Spot forward beyond frozen-equivalent tolerance {key}: {maximum}')
    return dict(audio_records=compared,requested=len(ids),used_torch=torch.__version__,
                max_error=max(r['max_abs_error'] for r in compared),device='CPU official Hugging Face frontend')


def jpeg(repo,assets,evidence):
    from PIL import Image,JpegImagePlugin,__version__,features
    pub=e(repo,'008')
    proto=read(pub.parent/'protocol.json')['m6']
    if __version__!=proto['pillow'] or features.version_feature('libjpeg_turbo')!=proto['libjpeg_turbo']:
        raise ValueError('JPEG codec does not match the frozen encoder')
    records=[]
    for quality in proto['qualities']:
        source=list(rows(pub/f'm6-q{quality}-media.jsonl.gz'))
        chosen=sorted(source,key=lambda r:seeded('jpeg',r['id']))[:4]
        for r in chosen:
            key=r['id']
            src=bound(assets/'QARC-NEXT-007B/media/jpg'/f'{key}.jpg',r['source_sha256'])
            with Image.open(src) as raw:
                rgb=raw.convert('RGB')
            handle=BytesIO()
            rgb.save(handle,format='JPEG',quality=quality,**proto['options'])
            encoded=handle.getvalue()
            with Image.open(BytesIO(encoded)) as im:
                px=im.convert('RGB')
                sampling=JpegImagePlugin.get_sampling(im)
            actual=[sha256(rgb.tobytes()).hexdigest(),sha256(encoded).hexdigest(),sha256(px.tobytes()).hexdigest()]
            expected=[r[k] for k in ('pre_rgb_sha256','jpeg_sha256','post_rgb_sha256')]
            if actual!=expected or sampling!=2:
                raise ValueError(f'JPEG media receipt does not reproduce {key} Q{quality}')
            records.append(dict(id=key,quality=quality,sampling=sampling,exact_byte_match=True,
                               pixel_hash_match=True,original_digest=r['source_sha256']))
    return dict(codec=proto,checks=records)


def vision(repo,assets,evidence):
    import torch
    from PIL import Image
    from torchvision.transforms import CenterCrop,Compose,InterpolationMode,Normalize,Resize,ToTensor

    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise ValueError('expected local CUDA for the image forward spot-check')
    img_root=assets/'public-rebuild-v1'
    expected=read(e(repo,'003')/'full-inputs.json')['inputs']['predictions/vit-full/scores.npz']
    clip_cache=arrays(bound(img_root/'predictions/vit-full/scores.npz',expected))
    sig_cache=arrays(bound(assets/'QARC-NEXT-003/siglip-full/scores.npz',
                           read(e(repo,'003')/'siglip-full-summary.json')['npz_sha256']))
    ids=sorted(clip_cache['ids'].tolist(),key=lambda key:seeded('vision-forward',key))[:6]
    cols=sorted(range(601),key=lambda i:seeded('visual-columns',clip_cache['mids'][i]))[:64]
    meta={r['ImageID']:r for r in table(e(repo,'002')/'images.csv')}
    indices=[clip_cache['ids'].tolist().index(k) for k in ids]
    images=[]
    for iid in ids:
        with Image.open(bound(img_root/'images'/f'{iid}.jpg',meta[iid]['sha256'])) as img:
            images.append(img.convert('RGB'))
    modeldir=img_root/'openai-clip'
    recipe=read(e(repo,'006').parent/'protocol.json')['inference']
    if git(modeldir,'rev-parse','HEAD').decode().strip()!=recipe['clip_source']:
        raise ValueError('changed OpenAI source')
    sys.path.insert(0,str(modeldir))
    import clip
    meta_weight=recipe['clip_weights']['ViT-B/32']
    weights=bound(img_root/'weights'/meta_weight['file'],meta_weight['sha256'])
    preprocess=Compose([Resize(224,interpolation=InterpolationMode.BICUBIC),CenterCrop(224),ToTensor(),
                        Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    model,_=clip.load(str(weights),device='cuda',jit=False)
    model.eval()
    clip_batch=read(img_root/'predictions/vit-full/summary.json')['batch_size']
    clip_ids=clip_cache['ids'].tolist()

    def image_for(i):
        iid=clip_ids[i]
        with Image.open(bound(img_root/'images'/f'{iid}.jpg',meta[iid]['sha256'])) as img:
            return preprocess(img.convert('RGB'))

    def unit(x):
        x=x.float()
        return (x/x.norm(dim=-1,keepdim=True)).cpu()

    with torch.inference_mode():
        prompts=clip.tokenize(['a photo of a '+name.lower() for name in clip_cache['names']])
        txt=torch.cat([unit(model.encode_text(part.cuda())) for part in prompts.split(128)])
        groups=sorted({i//clip_batch*clip_batch for i in indices})
        features={}
        for start in groups:
            batch_indices=list(range(start,min(start+clip_batch,len(clip_ids))))
            pics=unit(model.encode_image(torch.stack([image_for(i) for i in batch_indices]).cuda()))
            features.update(zip(batch_indices,pics,strict=True))
        value=(torch.stack([features[i] for i in indices]) @ txt.T).numpy()[:,cols]
    err1=float(np.max(np.abs(value-clip_cache['cos'][np.ix_(indices,cols)])))
    del model
    torch.cuda.empty_cache()
    sys.path.insert(0,str(assets/'QARC-NEXT-003/packages'))
    from transformers import AutoModel,AutoProcessor
    local=assets/'QARC-NEXT-003/siglip-model'
    for f,h in recipe['siglip_files'].items():
        bound(local/f,h['sha256'])
    net=AutoModel.from_pretrained(local,local_files_only=True,use_safetensors=True).cuda().eval()
    proc=AutoProcessor.from_pretrained(local,local_files_only=True)
    if (not np.array_equal(clip_cache['ids'],sig_cache['ids']) or
        not np.array_equal(clip_cache['mids'],sig_cache['mids'])):
        raise ValueError('different label or row axis')
    with torch.inference_mode():
        batch=proc(images=images,text=[f'This is a photo of {sig_cache["names"][j].lower()}.' for j in cols],
                   padding='max_length',truncation=True,return_tensors='pt').to('cuda')
        value2=net(**batch).logits_per_image.cpu().numpy()
    diff2=float(np.max(np.abs(value2-sig_cache['logits'][np.ix_(indices,cols)])))
    result=dict(ids=ids,mids=clip_cache['mids'][cols].tolist(),device='CUDA',torch=torch.__version__,
                vit_cosine_max_abs_difference=err1,siglip_logit_max_abs_difference=diff2,
                vit_historical_batch_size=clip_batch,vit_images_reencoded=len(features),
                tolerance={'cos':COS_TOL,'logits':VISION_LOGIT_TOL})
    if err1>COS_TOL or diff2>VISION_LOGIT_TOL:
        dump(evidence/'forward-vision-failure.json',result)
        raise ValueError('raw vision spot-check tolerance exceeded')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','assets','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=('audio','jpeg','vision'),required=True)
    args=p.parse_args()
    started=perf_counter()
    value=globals()[args.stage](args.repo,args.assets,args.out)
    dump(args.out/f'forward-{args.stage}.json',dict(value,wall_seconds=perf_counter()-started))
    print('RAW MEDIA SPOT CHECK',args.stage,'PASS',flush=True)
