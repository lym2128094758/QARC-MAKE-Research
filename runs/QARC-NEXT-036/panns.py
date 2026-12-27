"""Frozen 036 PANNs Cnn6 inference, weights-only loading and cached filter banks.
Architecture checked against qiuqiangkong/audioset_tagging_cnn pytorch/models.py Cnn6.
Run with public-rebuild-v1/.venv, explicit --assets if transferred.
"""
import argparse, csv, hashlib, json, math, time, wave
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(batch,W):
    def norm(x,n):
        return F.batch_norm(x,*[W[n+'.'+k] for k in ('running_mean','running_var','weight','bias')],training=False)
    def dense(x,n):
        return F.linear(x,W[n+'.weight'],W[n+'.bias'])
    x=F.pad(batch[:,None,:],(512,512),mode='reflect')
    power=sum(F.conv1d(x,W['spectrogram_extractor.stft.conv_'+k+'.weight'],stride=320).square() for k in ['real','imag'])
    mel=power.transpose(1,2)@W['logmel_extractor.melW']
    m=10*torch.log10(torch.clamp(mel,min=1e-10))
    x=norm(m[:,None].transpose(1,3),'bn0').transpose(1,3)
    for b in range(1,5):
        key=f'conv_block{b}'
        x=F.conv2d(x,W[key+'.conv1.weight'],padding=2)
        x=F.avg_pool2d(F.relu(norm(x,key+'.bn1')),2)
    x=x.mean(3)
    return dense(F.relu(dense(x.mean(2)+x.amax(2),'fc1')),'fc_audioset')

def decode(f,row):
    path=f/'audio-media'/(row['id']+'.wav')
    assert sha(path)==row['sha256']
    with wave.open(str(path),'rb') as a:
        assert a.getnchannels()==1 and a.getsampwidth()==2
        sr=a.getframerate()
        signal=np.frombuffer(a.readframes(a.getnframes()),'<i2').astype('f')/32768
    d=math.gcd(32000,sr)
    v=resample_poly(signal,32000//d,sr//d)[:320000]
    return np.pad(v,(0,320000-len(v)))

@torch.inference_mode()
def main(a):
    start=time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    f=a/'QARC-NEXT-010'
    w=a/'QARC-032-042/audio'
    ck=w/'cnn6.pth'
    assert hashlib.md5(ck.read_bytes()).hexdigest()=='e25e26b84585b14c7754c91e48efc9be'
    m=f/'audio-admitted-local.json'
    assert sha(m)==json.loads((Path(__file__).resolve().parents[1]/'QARC-NEXT-010/audio-freeze.json').read_bytes())['admitted_manifest_sha256']
    d=json.loads(m.read_bytes())
    axis=list(csv.DictReader((a/'QARC-NEXT-004/external/classindex').open(encoding='utf8')))
    assert all(axis[d['ast_output_indices'][mid]]['mid']==mid for mid in d['mids'])
    cpu=torch.load(ck,map_location='cpu',weights_only=True)['model']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    W={k:v.to(device) for k,v in cpu.items()}
    print('Model Cnn6',sha(ck),'manifest',sha(m),'torch',torch.__version__,'device',device,flush=True)
    rec=d['fit']+d['eval']
    rows=[]
    for i in range(0,len(rec),8):
        path=w/f'batch-{i:03}.npy'
        side=path.with_suffix('.json')
        signature=[sha(ck),sha(m),sha(Path(__file__)),i]
        if i and side.exists() and json.loads(side.read_bytes())==[signature,sha(path)]:
            rows.append(np.load(path))
            continue
        arr=torch.from_numpy(np.stack([decode(f,r) for r in rec[i:i+8]]))
        scores=run(arr.to(device),W).cpu()
        if not i:
            err=torch.max(torch.abs(scores[:2]-run(arr[:2],cpu))).item()
            print('CPU vs GPU two max logit delta',err,flush=True)
            assert err<.001
        assert torch.isfinite(scores).all() and scores.shape==(len(arr),527)
        np.save(path,scores.numpy())
        side.write_text(json.dumps([signature,sha(path)]))
        print(i,len(scores),sha(path),round(time.perf_counter()-start,3),flush=True)
        rows.append(scores.numpy())
    z=np.concatenate(rows)
    assert z.shape==(319,527)
    np.save(w/'panns.npy',z)
    print('complete',sha(w/'panns.npy'),'wall_s',time.perf_counter()-start,'peak_gpu_bytes',torch.cuda.max_memory_allocated())
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--assets',type=Path,default=Path('E:/QARC-Research-Assets'))
    main(args.parse_args().assets)
