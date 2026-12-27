"""SINGA:PURA leave-sensor-out pilot. --metadata without audio. --prepare requires MD5-verified archives.
No raw media, IDs, human labels, geodata, or private paths written to the public output.
"""
import argparse,collections,csv,gzip,hashlib,io,itertools,json,math,os,shutil,struct,sys,tarfile,time,zipfile,zlib
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from scipy.signal import resample_poly
from scipy.fft import rfft
H=Path(__file__).resolve().parent
R=H.parent.parent
plan=json.loads((H/'independent-plan.json').read_bytes())
S=25*2**40
EPS=S//10
if not __debug__:raise RuntimeError('enable assertions')
def fp(p,alg='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def sha(x):return hashlib.sha256(x).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_bytes((json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode())
    tmp.replace(p)
def valid(p):return p.exists() and fp(p,'md5')==plan['md5'][p.name]
def meta(A):
    for key in ('Readme.md','labelled_metadata_public.csv','labels_public.zip'):
        if not valid(A/key):raise ValueError('metadata archive mismatch')
    with (A/'labelled_metadata_public.csv').open(encoding='utf-8-sig') as f:
        tab=[(Path(r['filename']).stem,r['sensor_id']) for r in csv.DictReader(f)]
    meta=dict(tab)
    assert len(meta)==len(tab)==6547
    # Counts from official Readme.md label taxonomy, omit Others. Unknown is allowed per coarse.
    lengths=(3,4,3,3,4,2,5,2,3,1,3,2,1)
    codes=sorted([str(i) for i in range(1,14)]+[f'{i}-{j}' for i,n in enumerate(lengths,1) for j in range(1,n+1)])
    allowed={k for k in codes if '-' in k}|{f'{i}-0' for i in range(14)}|{f'0-{j}' for j in range(1,5)}
    invalid=collections.Counter();people=collections.Counter();mismatch=0
    data={}
    with zipfile.ZipFile(A/'labels_public.zip') as z:
        files=[p for p in z.namelist() if p.endswith('.csv')]
        assert len(files)==len({Path(p).stem for p in files})==6547
        for p in sorted(files):
            key=Path(p).stem
            rows=list(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig'))))
            labels={r['event_label'] for r in rows}
            people[len({r['annotator'] for r in rows})]+=1
            if not labels or not labels<=allowed:
                invalid.update(labels-allowed or ['empty']);continue
            if key not in meta:mismatch+=1;continue
            parents={c.split('-')[0] for c in labels}
            values=[]
            for c in codes:
                if '-' not in c:values.append(int(c in parents))
                elif c in labels:values.append(1)
                elif c.split('-')[0]+'-0' in labels:values.append(-1)
                else:values.append(0)
            data[key]=(meta[key],values)
    sensors=sorted(set(meta.values()))
    yy=np.array([a[1] for a in data.values()])
    stats=dict(status='metadata only; consent to use from author Readme.md CC BY-SA 4.0; label occupancy is not ground truth absence',
        source=plan['source'],raw=len(tab),devices=len(sensors),sizes=sorted(collections.Counter(meta.values()).values()),annotators=people,
        invalid_codes=invalid,unmatched_annotation_stems=mismatch,metadata_eligible=len(data),codes=codes,
        trainable_positive=(yy==1).sum(0).tolist(),unknown=(yy<0).sum(0).tolist(),md5={k:v for k,v in plan['md5'].items() if k.startswith(('Readme','labelled_meta','labels_'))})
    write(H/'metadata.json',stats)
    print('Metadata',len(tab),len(sensors),len(data),'invalid codes',dict(invalid),'unmatched',mismatch,flush=True)
    return data,codes

def flacs(A):
    # Split ZIP sequential local records, verify file bytes by per-member CRC as well as archive MD5.
    names=[f'labelled.z0{i}' for i in range(1,5)]+['labelled.zip']
    for name in names:
        if not valid(A/name):raise ValueError('archive incomplete: '+name)
    parts=iter(names)
    f=(A/next(parts)).open('rb')
    def read(n):
        nonlocal f
        b=f.read(n)
        while len(b)<n:
            f.close();f=(A/next(parts)).open('rb');b+=f.read(n-len(b))
        return b
    try:
        assert read(4)==b'PK\x07\x08'
        while True:
            sig=read(4)
            if sig==b'PK\x01\x02':break
            assert sig==b'PK\x03\x04'
            ver,flag,method,t,d,crc,csize,usize,n,x=struct.unpack('<5H3I2H',read(26))
            assert not flag&9 and method in (0,8) and max(csize,usize)<64*1024**2
            name=read(n).decode('utf8')
            read(x)
            b=read(csize)
            if method==8:b=zlib.decompress(b,-15)
            assert len(b)==usize and zlib.crc32(b)==crc
            if name.lower().endswith('.flac'):yield Path(name).stem,b
    finally:f.close()

def sf_digest(blob,sf):
    x,sr=sf.read(io.BytesIO(blob),dtype='int16',always_2d=True)
    assert x.shape[1] in (1,7)
    v=x.astype('f').mean(1)/32768
    g=math.gcd(8000,sr)
    s=resample_poly(v,8000//g,sr//g)
    pcm=np.clip(np.rint(s*32768),-32768,32767).astype('<i2')
    return (sha(blob),sha(x.astype('<i2',copy=False).tobytes()),sha(pcm.tobytes())),s
def reference(A,sf):
    root=A.parent.parent
    prev=[set(),set(),set()]
    def put(blob):
        h,_=sf_digest(blob,sf)
        for z,v in zip(prev,h):z.add(v)
    f=root/'QARC-NEXT-010'
    info=json.loads((f/'audio-admitted-local.json').read_bytes())
    n=0
    for row in info['fit']+info['eval']:
        blob=(f/'audio-media'/(row['id']+'.wav')).read_bytes()
        assert sha(blob)==row['sha256']
        put(blob);n+=1
    d=root/'QARC-NEXT-004/external/sonyc-annotations.csv'
    assert fp(d,'md5')=='70b507b15bb4cfcce4870925302f276b'
    with d.open(encoding='utf8') as stream:
        allowed={r['audio_filename'] for r in csv.DictReader(stream) if r['split'] in ('train','validate')}
    p=root/'QARC-032-042/audio/audio-0.tar.gz'
    assert fp(p,'md5')=='bbb4dbae7d2e58e18d24878b9ee1eb51'
    with tarfile.open(p,'r|gz') as tf:
        for e in tf:
            if Path(e.name).name in allowed:
                put(tf.extractfile(e).read());n+=1
    print('Referenced waveforms',n,flush=True)
    assert n==319+973
    return prev

def features(x):
    windows=np.lib.stride_tricks.sliding_window_view(x,256)[::128]
    power=np.abs(rfft(windows*np.hanning(256).astype('f'),axis=1))[:,1:]**2
    z=np.log1p(1e4*np.stack([v.mean(1) for v in np.array_split(power,20,axis=1)],axis=1))
    return np.r_[z.mean(axis=0),z.std(axis=0)]

def prepare(A):
    sys.path.insert(0,str(A/'deps'))
    import soundfile as sf
    data,codes=meta(A)
    if shutil.disk_usage(A).free<8*2**30:raise RuntimeError('reserve')
    t=time.perf_counter()
    prior=reference(A,sf)
    cache=A/('cache-'+fp(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)
    items=[];seen=set()
    for key,blob in flacs(A):
        assert key not in seen
        seen.add(key)
        if key not in data:continue
        edge=cache/(sha(blob)+'.json')
        if edge.exists():
            hist,f=json.loads(edge.read_bytes())
            assert sha(blob)==hist[0]
        else:
            hist,sig=sf_digest(blob,sf)
            f=features(sig).tolist()
            write(edge,[hist,f])
        items.append((key,hist,f))
        if len(items)%500==0:print('decoded',len(items),round(time.perf_counter()-t,2),flush=True)
    assert len(seen)==6547
    duplicates=[collections.Counter(item[1][k] for item in items) for k in range(3)]
    group=collections.Counter();pool=[]
    for key,d,x in items:
        if any(t in prev for t,prev in zip(d,prior)):group['cross_source']+=1
        elif any(hist[t]>1 for t,hist in zip(d,duplicates)):group['internal']+=1
        else:pool.append((sha(key.encode()),*data[key],x))
    pool.sort()
    keys,sensors,y,x=zip(*pool)
    rank={u:i for i,u in enumerate(sorted(set(sensors),key=lambda s:sha(('053:'+s).encode())))}
    assert len(rank)>=2
    X=np.array(x,dtype='d');Y=np.array(y);folds=np.array([rank[s] for s in sensors])
    assert X.shape==(len(pool),40) and np.isfinite(X).all()
    np.savez_compressed(A/'features.npz',X=X,y=Y,folds=folds,codes=codes)
    write(H/'admission.json',dict(source=plan['source'],eligible_metadata=len(data),admitted=len(pool),clips=len(seen),
        drop_no_waveform=len(set(data)-seen),exclusions=group,folds=len(rank),order_hash=sha(('\n'.join(keys)).encode()),
        feature_sha256=fp(A/'features.npz'),code=fp(Path(__file__)),plan=fp(H/'independent-plan.json'),soundfile=sf.__version__))
    return A/'features.npz'

def fit(A):
    p=A/'features.npz'
    assert fp(p)==json.loads((H/'admission.json').read_bytes())['feature_sha256']
    with np.load(p) as z:
        X,y,groups,codes=(z[k] for k in ('X','y','folds','codes'))
    scores=[]
    for j in sorted(set(groups)):
        test=groups==j
        x=(X-X[~test].mean(0))/np.maximum(X[~test].std(0),1.e-12)
        pos=(y[~test]==1).sum(0);neg=(y[~test]==0).sum(0)
        available={c for c,a,b in zip(codes,pos,neg) if min(a,b)>=2}
        edge=[(c.split('-')[0],c) for c in codes if '-' in c and c in available and c.split('-')[0] in available]
        axis=sorted({k for e in edge for k in e})
        if len(axis)<4:raise ValueError('small fold')
        vals=[]
        for k in axis:
            response=y[:,list(codes).index(k)]
            train=~test & (response>=0)
            center=x[train].mean(0);design=x[train]-center
            target=response[train].mean()
            a=np.linalg.solve(design.T@design+np.eye(design.shape[1]),design.T@(response[train]-target))
            aug=np.vstack((design,np.eye(design.shape[1])))
            coef=np.linalg.lstsq(aug,np.r_[response[train]-target,np.zeros(design.shape[1])],rcond=None)[0]
            assert np.max(np.abs((x[test]-center)@(coef-a)))<1e-9
            vals.append(target+(x[test]-center)@a)
        z=np.stack(vals,axis=1)
        rows=np.rint(np.clip(z,0,1)*2**40).astype(np.int64)*25
        scores.append(dict(fold=int(j),train=int((~test).sum()),test=int(test.sum()),axis=list(map(str,axis)),
            clipped=int(((z<0)|(z>1)).sum()),scores=rows.tolist()))
    with gzip.GzipFile(str(H/'singapore.json.gz'),'wb',mtime=0) as f:
        f.write(json.dumps(scores,separators=(',',':')).encode())
def evaluate(check=False):
    p=H/'singapore.json.gz'
    scored=json.load(gzip.open(p))
    result=[]
    for row in scored:
        axis=row['axis']
        edges=[(axis.index(c.split('-')[0]),k) for k,c in enumerate(axis) if '-' in c]
        x=np.array(row['scores'],dtype=np.int64)
        n=x.shape[0];assert len(axis)==x.shape[1] and n==row['test']
        q=np.argsort(-x,axis=1,kind='stable')[:,:4]
        allrows=np.arange(n)[:,None]
        a,b=np.array(edges).T
        assert not set(a)&set(b)
        gap=x[:,b]-x[:,a]-EPS
        query=np.zeros_like(x,dtype=bool);query[allrows,q]=1
        for t in (15,20,30):
            tau=S*t//100
            eligible=(gap<=2*tau).all(1)
            active=gap>tau*((~query[:,a]).astype(int)+(~query[:,b]).astype(int))
            cost=active.sum(1)
            hit=np.zeros_like(x)
            for l,(i,j) in enumerate(edges):hit[:,i]+=active[:,l];hit[:,j]+=active[:,l]
            event=eligible&(hit[allrows,q].max(1)<cost)
            def ok(hold,release):
                lo=np.maximum(x-tau,0);up=np.minimum(x+tau,S)
                if hold:lo[allrows,q]=up[allrows,q]=x[allrows,q]
                if release is not None:
                    ix=np.arange(n),q[:,release]
                    lo[ix]=0;up[ix]=S
                for i,j in edges:lo[:,i]=np.maximum(lo[:,i],lo[:,j]-EPS)
                return (lo<=up).all(1)
            d=np.stack([ok(False,r) for r in range(4)]).all(0)
            k=d&~np.stack([ok(True,r) for r in range(4)]).any(0)
            assert np.array_equal(d,eligible) and np.array_equal(k,event)
            result.append(dict(fold=row['fold'],tau=t/100,N=n,nodes=len(axis),edges=len(edges),
                clips_positive=int((gap>0).any(1).sum()),clips_two=int(((gap>0).sum(1)>=2).sum()),
                D=int(d.sum()),need=int((d&(cost>0)).sum()),K=int(k.sum()),events=np.where(k)[0].tolist(),
                clipped=row['clipped']))
    summary=[]
    for tau in [.15,.20,.30]:
        filt=[r for r in result if r['tau']==tau]
        tot={k:sum(r[k] for r in filt) for k in ('N','D','K','need','clips_positive','clips_two','clipped')}
        summary.append(dict(tau=tau,**tot,sensors=len(filt),positive_sensors=sum(r['K']>0 for r in filt),
            K_N=tot['K']/tot['N'],K_D=tot['K']/tot['D'] if tot['D'] else None))
    out=dict(summary=summary,per_fold=result,scores=fp(p),code=fp(Path(__file__)),plan=fp(H/'independent-plan.json'))
    if check:assert out==json.loads((H/'singapore.json').read_bytes())
    else:write(H/'singapore.json',out)
    print('PASS independent raw edge and closed form',summary,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,default=Path('E:/QARC-Research-Assets/QARC-044-055/audio'))
    parser.add_argument('--mode',choices=['metadata','run','check'],default='check')
    args=parser.parse_args()
    t=time.perf_counter()
    if args.mode=='metadata':meta(args.assets)
    if args.mode=='run':
        prepare(args.assets)
        fit(args.assets)
        evaluate()
    if args.mode=='check':evaluate(True)
    print('runtime',time.perf_counter()-t)
