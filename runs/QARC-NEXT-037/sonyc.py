"""New SONYC-UST pilot. Uses official v2.3.0 audio-0.tar.gz first split.
Local: python -I sonyc.py --assets E:/QARC-Research-Assets
Public: python -I sonyc.py
"""
import argparse,csv,hashlib,io,json,math,tarfile,time,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import rfft
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'QARC-NEXT-036'))
from analysis import direct,classify,counts,csvout,publish,scores,S,TAU,digest

def md5(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'md5').hexdigest()
def sha(data):return hashlib.sha256(data).hexdigest()
def mono(data):
    sr,x=wavfile.read(io.BytesIO(data))
    assert x.ndim==1 and x.dtype==np.dtype('int16')
    div=math.gcd(8000,sr)
    sig=resample_poly(x.astype('f')/32768,8000//div,sr//div)
    return [sha(data),sha(x.tobytes()),sha(np.clip(np.rint(sig*32768),-32768,32767).astype('<i2').tobytes())],sig
def features(x):
    slices=np.lib.stride_tricks.sliding_window_view(x,256)[::128]
    sp=np.abs(rfft(slices*np.hanning(256).astype('f'),axis=1))[:,1:]**2
    z=np.log1p(1e4*np.stack([v.mean(1) for v in np.array_split(sp,20,axis=1)],axis=1))
    return np.r_[z.mean(axis=0),z.std(axis=0)]
def prepare(a):
    ext=a/'QARC-NEXT-004/external'
    w=a/'QARC-032-042/audio'
    f=a/'QARC-NEXT-010'
    media=w/'audio-0.tar.gz'
    annot=ext/'sonyc-annotations.csv'
    tax=ext/'sonyc-dcase-ust-taxonomy.yaml'
    targets={'audio-0.tar.gz':(media,'bbb4dbae7d2e58e18d24878b9ee1eb51'),
             'annotations.csv':(annot,'70b507b15bb4cfcce4870925302f276b'),
             'dcase-ust-taxonomy.yaml':(tax,'6c1cca1c4c383a6ebb0cb71cb74fe3a9')}
    for n,(file,h) in targets.items():assert md5(file)==h,n
    print('Verified all release MD5 digests',flush=True)
    info=json.loads((f/'audio-admitted-local.json').read_bytes())
    prev=[set() for _ in range(3)]
    for r in info['fit']+info['eval']:
        data=(f/'audio-media'/(r['id']+'.wav')).read_bytes()
        codes,_=mono(data)
        assert codes[:2]==[r['sha256'],r['pcm_sha256']]
        for c,k in zip(prev,codes):c.add(k)
    with annot.open(encoding='utf8') as stream:
        rr=csv.DictReader(stream)
        columns={k.split('_')[0]:k for k in rr.fieldnames if k.endswith('_presence')}
        codes=sorted(k for k in columns if not k.endswith('X') and k not in {'3','3-1','6-3','7-3'})
        labels={k:columns[k].split('_')[1] for k in codes}
        ratings=defaultdict(list);meta={}
        for row in rr:
            key=row['audio_filename']
            split=row['split']
            if key in meta:assert meta[key]==(split,row['sensor_id'])
            meta[key]=(split,row['sensor_id'])
            if split not in ('train','validate'):continue
            person=int(row['annotator_id'])
            if person<0:continue
            ratings[key].append((person,[int(row[columns[k]]) for k in codes]))
    items=[]
    reason=Counter();members=set()
    tic=time.perf_counter()
    with tarfile.open(media,'r|gz') as file:
        for item in file:
            if not item.name.endswith('.wav'):continue
            key=Path(item.name).name
            assert key not in members
            members.add(key)
            if key not in meta:
                reason['no_metadata']+=1
                continue
            split,sensor=meta[key]
            if split not in ('train','validate'):
                reason['test_never_decoded']+=1
                continue
            subset=ratings[key]
            if not subset:
                reason['no_valid_annotator']+=1
                continue
            verified=[y for k,y in subset if k==0]
            assert len(verified)<=1
            ys=np.array(verified or [y for k,y in subset if k>0],float)
            assert set(np.unique(ys))<={-1,0,1}
            obs=(ys>=0).sum(0)
            y=np.maximum(ys,0).sum(0)/np.where(obs>0,obs,np.nan)
            blob=file.extractfile(item).read()
            hashes,x=mono(blob)
            items.append((key,split,sensor,bool(verified),y,hashes,features(x)))
            if len(items)%200==0:print('Extracted',len(items),'seconds',round(time.perf_counter()-tic,2),flush=True)
    hits=[Counter(r[5][j] for r in items) for j in range(3)]
    pool=[]
    for obj in items:
        if any(k in prev[i] for i,k in enumerate(obj[5])):reason['FSD_match']+=1
        elif any(hits[i][k]>1 for i,k in enumerate(obj[5])):reason['SONYC_match']+=1
        else:pool.append(obj)
    pool.sort(key=lambda r:sha(('N037:'+r[0]).encode()))
    keys,roles,sensors,verified,y,_,X=zip(*pool)
    sensors=np.array([sha(('sensor-037-'+s).encode())[:8] for s in sensors])
    role=np.array(roles)
    train=role=='train';val=role=='validate'
    assert not (set(sensors[train])&set(sensors[val]))
    assert train.sum()>=100 and val.sum()>=25
    y=np.stack(y)
    X=np.stack(X).astype('d')
    # Keep published edges whose two output heads both have two-sided support.
    positive=(y[train]>=.5).sum(0)
    negative=(y[train]<.5).sum(0)
    available={code for code,n,m in zip(codes,positive,negative) if min(n,m)>=2}
    edges=[(k[:1],k) for k in codes if '-' in k and k in available and k[:1] in available]
    chosen=sorted({c for e in edges for c in e})
    cols=[codes.index(c) for c in chosen]
    print('pools',len(members),dict(reason),train.sum(),val.sum(),'nodes',len(cols),'edges',len(edges),flush=True)
    assert len(edges)>=2 and len(cols)>=4
    # No validation data are used for fitting.
    np.savez_compressed(HERE/'features.npz',X=X,y=y[:,cols],train=train,verified=verified,sensor=sensors)
    publish(HERE/'cohort.json',dict(source='SONYC-UST 2.3.0 audio-0',archive_files=len(members),reasons=dict(reason),train=int(train.sum()),validation=int(val.sum()),
             sensors=[len(set(sensors[train])),len(set(sensors[val]))],verified=[int(sum(np.array(verified)[r])) for r in (train,val)],
             overlap_checks_FSD=len(info['fit'])+len(info['eval']),axis=chosen,names=labels,edges=edges,
             output_support={c:[int(n),int(m)] for c,n,m in zip(codes,positive,negative)},
             skipped=sorted(set(codes)-set(chosen)),key_order_sha=sha('\n'.join(keys).encode()),
             inputs_MD5={k:h for k,(p,h) in targets.items()},features_sha256=digest(HERE/'features.npz')))
def analyse():
    conf=json.loads((HERE/'cohort.json').read_bytes())
    axis=conf['axis']
    edges=[(axis.index(a),axis.index(b)) for a,b in conf['edges']]
    assert conf['features_sha256']==digest(HERE/'features.npz')
    npz=np.load(HERE/'features.npz')
    X,y,train,sensor=(npz[k] for k in ('X','y','train','sensor'))
    assert set(sensor[train]).isdisjoint(sensor[~train])
    x=(X-X[train].mean(0))/np.maximum(X[train].std(0),1e-12)
    pred=[]
    for c in y.T:
        valid=train&np.isfinite(c)
        mean=x[valid].mean(0)
        design=x[valid]-mean
        center=c[valid].mean()
        beta=np.linalg.solve(design.T@design+np.eye(design.shape[1]),design.T@(c[valid]-center))
        pred.append(center+(x[~train]-mean)@beta)
    raw=np.stack(pred,axis=1)
    matrix=scores(np.clip(raw,0,1))
    q=np.argsort(-matrix,axis=1,kind='stable')[:,:4]
    stats=[];detail=[];groups=[]
    for t in TAU:
        tau=round(t*S)
        d,k,comp=classify(matrix,q,edges,tau)
        dd,kk,_=direct(matrix,q,edges,tau,True)
        assert np.array_equal(d,dd) and np.array_equal(k,kk)
        stats.append(dict(tau=t,**counts(d,k,d|~d),comparable=int(comp.sum()),comparable_D=int((comp&d).sum()),
                     positive_sensors=len(set(sensor[~train][k])),pinned_violations=int(sum(np.any((q==a),1).astype(int)@((q==b).any(1)&(matrix[:,b]-matrix[:,a]>S//10)) for a,b in edges))))
        for i,row in enumerate(q):
            detail.append(dict(row_index=i,tau=t,query=' '.join(axis[j] for j in row),D=int(d[i]),K=int(k[i]),comparable=int(comp[i])))
        for j,u in enumerate(sorted(set(sensor[~train]))):
            groups.append(dict(sensor_rank=j,tau=t,**counts(d,k,sensor[~train]==u)))
    print(stats)
    print('clipped scores',int(((raw<0)|(raw>1)).sum()),'of',raw.size)
    print('first N independent eligible for 1% rate and <=0.5 pp Wilson halfwidth',
          next(n for n in range(1,100000) if 1.95996398454*math.sqrt(.01*.99/n+1.95996398454**2/(4*n*n))/(1+1.95996398454**2/n)<=.005))
    csvout(HERE/'conditions.csv',stats);csvout(HERE/'records.csv',detail);csvout(HERE/'sensors.csv',groups)
    np.save(HERE/'raw_validation_scores.npy',raw)
    return stats
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path)
    args=parser.parse_args()
    start=time.perf_counter()
    if args.assets:prepare(args.assets)
    analyse()
    print('wall_s',time.perf_counter()-start)
