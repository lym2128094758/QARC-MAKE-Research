"""Positive-centroid retrieval and linear multinomial mention model. One CPU thread."""
from fetch import *
import sys,platform,subprocess as sp,collections as co,datetime as dt
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,scipy
from scipy.sparse import csr_matrix
from scipy.special import logsumexp,softmax
if not __debug__:raise RuntimeError('assertions required')
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(p.read_bytes())
def fp(x):return hashlib.sha256(x.tobytes()).hexdigest()
def meta(name):
    return dict(experiment_id='NEXT-019',run_id=name,git_commit=sp.check_output(['git','log','-1','--format=%H','--',Path(sys.argv[0]).name],cwd=Path(__file__).resolve().parent).decode().strip(),dataset='Princeton WordNet Gloss Corpus noun.xml',dataset_version='3.0',dataset_hash=sha(H/'sources.json'),model=name,configuration=sha(H/'PLAN.json'),split='train/fit/analysis',sample_count=[40000,250,1000],start_time=now(),hardware='CPU AMD Ryzen 9 7845HX, one BLAS thread',environment=[platform.python_version(),np.__version__,scipy.__version__,platform.system()],exit_status='started',failure_reason=None)
def load():
    graph=read(H/'graph.json');assert sha(A/'gloss-local.json')==graph['prepared_sha']
    data=read(A/'gloss-local.json');freq=co.Counter(k for _,w,_ in data[1250:] for k in w);N=len(data)-1250
    vocab=sorted(freq,key=lambda k:(-freq[k],k))[:12000]
    index={w:i for i,w in enumerate(vocab)}
    idf=np.log((N+1)/(1+np.array([freq[w] for w in vocab])))+1
    ids=[];start=[0];labels=[];counts=[0]
    for u,words,tags in data:
        ids.extend(index[w] for w in words if w in index)
        start.append(len(ids))
        labels.extend(tags);counts.append(len(labels))
    X=csr_matrix((idf[ids],ids,start),shape=(len(data),len(vocab)))
    X=X.multiply(1/np.maximum(np.sqrt(X.multiply(X).sum(1)),1e-12)).tocsr()
    Y=csr_matrix((np.ones(len(labels)),labels,counts),shape=(len(data),len(graph['axis'])))
    bins=[int(hashlib.sha256(w.encode()).hexdigest(),16)%2048 for w in vocab]
    M=csr_matrix((np.ones(len(bins)),(range(len(bins)),bins)),shape=(len(bins),2048))
    return X,Y,M
def run():
    X,Y,M=load()
    print('features',X.shape,'tokens',X.nnz,'positive cells',Y.nnz,'zero feature rows',np.sum(np.diff(X.indptr[:1251])==0),flush=True)
    Xt=X[1250:];Yt=Y[1250:];Z=(X@M).tocsr();mask=np.asarray(Yt.sum(1)).ravel()>0
    Zt=Z[1250:][mask];Yu=Yt[mask]
    Yu=Yu.multiply(1/Yu.sum(1)).tocsr();target=(Zt.T@Yu).toarray();N=Zt.shape[0]
    for seed in [None]+read(H/'PLAN.json')['seeds']:
        name='centroid' if seed is None else 'linear-'+str(seed)
        dst=H/(name+'.json')
        if dst.exists() and (A/(name+'.npy')).exists():
            assert sha(A/(name+'.npy'))==read(dst)['score_file_sha']
            print('reused',name,flush=True);continue
        z=meta(name);t=time.perf_counter();z['seed']=seed
        if seed is None:
            W=(Yt.T@Xt).tocsr()
            W=W.multiply(1/np.maximum(np.sqrt(W.multiply(W).sum(1)),1e-12)).tocsr()
            scores=(X[:1250]@W.T).toarray();z['model_checkpoint']=fp(W.data)+':'+fp(W.indices)+':'+fp(W.indptr)
            z['method']='cosine to observed-positive centroid'
        else:
            W=np.random.default_rng(seed).normal(0,.01,size=target.shape)
            z['initial']=fp(W);z['loss']=[]
            for step in range(50):
                grad=-target.copy();loss=0.
                for i in range(0,N,1024):
                    tile=Zt[i:i+1024];pred=tile@W
                    offset=logsumexp(pred,axis=1,keepdims=True)
                    loss+=float(offset.sum())
                    pred-=offset;np.exp(pred,out=pred)
                    grad+=tile.T@pred
                if step in [0,9,24,49]:
                    z['loss'].append([step,(loss-float(np.sum(W*target)))/N+.0001*np.sum(W**2)])
                    print(name,step,z['loss'][-1][1],flush=True)
                W-=40*(grad/N+.0002*W)
            scores=Z[:1250]@W
            z['model_checkpoint']=fp(W);z['method']='uniform target over observed classes, multinomial softmax'
            np.save(A/(name+'-weights.npy'),W)
        assert scores.shape==(1250,440) and np.isfinite(scores).all()
        np.save(A/(name+'.npy'),scores)
        z.update(output_path=name+'.npy (local only)',score_file_sha=sha(A/(name+'.npy')),metric_definition='raw cosine or logit before holdout calibration',end_time=now(),runtime=time.perf_counter()-t,exit_status='passed')
        if dst.exists():
            assert read(dst)['score_file_sha']==z['score_file_sha']
            save(A/(name+'-repeat.json'),z)
        else:save(dst,z)
        print(name,'saved',round(z['runtime'],3),flush=True)
if __name__=='__main__':run()
