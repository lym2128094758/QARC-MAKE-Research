"""Public certificate replay; --local additionally checks every original and shared forest decision."""
from pathlib import Path
import json,csv,math,gzip,sys,hashlib,collections as co,os
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent
def get(name):return json.loads((H/(name+'.json')).read_bytes())
def gz(name):
    with gzip.open(H/(name+'.jsonl.gz'),'rb') as f:yield from map(json.loads,f)
g=get('graph');doc=get('audit')
E=list(map(tuple,g['edges']));choices={int(v):a for v,a in doc['shared']['choices'].items()}
par=co.defaultdict(list)
for a,b in E:par[b].append(a)
assert set(choices)=={b for b in par if len(par[b])>1} and all(a in par[b] for b,a in choices.items())
F=[(a,b) for a,b in E if choices.get(b,a)==a]
S=25*2**40
def verify_local(r,samples):
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
    import numpy as np
    from scipy.special import expit,softmax
    A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-LONG-002/C'
    model=r['model'];src=A/(model+'.npy')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==get(model)['score_file_sha']
    v=np.load(src);assert (v[:250].mean(),v[:250].std())==(r['mu'],r['sd'])
    if r['mode']=='fit':v=expit((v-r['mu'])/r['sd'])
    elif model!='centroid':v=softmax(v,axis=1)
    s=np.rint(v*2**40).astype(np.int64)*25
    assert hashlib.sha256(s.astype('<i8').tobytes()).hexdigest()==r['score_sha']
    s=s[250:]
    order=np.lexsort((np.broadcast_to(np.arange(s.shape[1]),s.shape),-s),axis=1)[:,:4]
    assert order.tolist()==[x[2] for x in samples]
    t=round(r['tau']*S)
    def status(scores,q,edges):
        ix=np.arange(len(q));d=np.ones(len(q),bool);k=np.ones(len(q),bool)
        for release in q.T:
            for joint in (True,False):
                high=np.minimum(scores+t,S);low=np.maximum(scores-t,0)
                if joint:
                    for a in q.T:high[ix,a]=low[ix,a]=scores[ix,a]
                high[ix,release]=S;low[ix,release]=0
                for a,b in edges:high[:,b]=np.minimum(high[:,b],high[:,a]+S//10)
                valid=np.all(high>=low,axis=1)
                if joint:k&=~valid
                else:d&=valid
        return d,k&d
    d,k=status(s,order,E)
    assert np.array_equal(d,[x[3] for x in samples]) and np.array_equal(k,[x[4] for x in samples])
    if np.any(k):
        assert status(s[k],order[k],F)[1].all()
        for i in np.where(k)[0]:
            key=samples[i][1];c=samples[i][0]
            for path,_,margin in cert[c,key][0]:
                a,b=path[0],path[-1]
                assert s[i,b]-s[i,a]-(len(path)-1)*(S//10)-t*((a not in order[i])+(b not in order[i]))==margin
records=co.defaultdict(list)
for row in gz('samples'):records[row[0]].append(row)
cert={(c,k):(paths,needed) for c,k,paths,needed,_ in gz('paths')}
assert len(cert)==doc['shared']['events'] and doc['shared']['lower']==doc['shared']['upper']==0
assert set(records)==set(range(len(doc['results'])))
positive=set();units=set()
for r in doc['results']:
    C=r['cell'];rows=records[C]
    assert r['N']==len(rows)==len({x[1] for x in rows})
    assert (r['D'],r['K'])==(sum(x[3] for x in rows),sum(x[4] for x in rows))
    assert sum(bool(set(x[2])&choices.keys()) for x in rows)==r['Qmulti']
    for c,key,q,d,k in rows:
        units.add(key)
        if not k:continue
        assert d and len(set(q))==4
        positive.add((c,key))
        paths,needed=cert[c,key]
        surviving=[]
        for path,x,margin in paths:
            assert all(e in E for e in zip(path,path[1:])) and set(x)==set(q)&{path[0],path[-1]} and x and margin>0
            if all(e in F for e in zip(path,path[1:])):surviving.append(set(x))
        assert surviving and not set.intersection(*surviving)
    if '--local' in sys.argv:verify_local(r,rows)
assert set(cert)==positive
assert len(set(get('linear-'+str(seed))['initial'] for seed in get('PLAN')['seeds']))==5
print('PASS',len(records),'cells',len(units),'analysis units',len(cert),'events all retained by ONE forest with',len(F),'edges')
print('verified scores and raw upper propagation' if '--local' in sys.argv else 'public mode: archived paths/assignments/counts only')
