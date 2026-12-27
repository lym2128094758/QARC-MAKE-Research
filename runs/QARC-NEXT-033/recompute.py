"""Only resolved direct evidence enters the primary NEXT-031 endpoint. Private row exports."""
import sys,json,csv,subprocess,gzip,hashlib,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review import Store,load,P,ROOT,REPO,writecsv
HERE=Path(__file__).resolve().parent
def view(x):
    return {(k,m,c):v['methods'][m][c] for k,v in x['m5'].items() for m in ('violation','lowest','random50') for c in ('0.5','1','2')}
def fold(state):
    ys=list(state.values())
    return dict(cross=sum(a<0<b for a,b in ys),zero=sum(a==0==b for a,b in ys),touch=sum(a==0<b or a<0==b for a,b in ys),positive=sum(a>0 for a,b in ys),negative=sum(b<0 for a,b in ys))
def process(base,after,csvfile,export,tag):
    labels={(r['dataset'],r['u'],int(r['q'])):int(r['label']) for r in csv.DictReader(csvfile.open(encoding='utf-8-sig')) if r['label']}
    groups=defaultdict(list);weights=defaultdict(set);impact=defaultdict(list)
    with gzip.open(REPO/'runs/QARC-NEXT-014/evidence/per-contract.jsonl.gz') as f:
        for r in map(json.loads,f):
            key=f"{r['dataset']}/{r['model']}/{r['delta']}"
            groups[key].append(r)
    prec=view(base);post=view(after)
    before={k:r['identified_outer'] for k,r in prec.items()};now={k:r['identified_outer'] for k,r in post.items()}
    diff=[];loss=[]
    for k,(lo,hi) in now.items():
        a,b=before[k];h=post[k]['endpoint_percentiles_rows_025_975']
        if lo<a-1e-12 or hi>b+1e-12:raise ValueError('identified interval expanded')
        diff.append([*k,a,b,lo,hi,b-a-hi+lo,*h[0],*h[1]])
    for g,rows in sorted(groups.items()):
        n=len(rows);rng=random.Random(31001)
        idx=np.array([rng.choices(range(n),k=n) for _ in range(2000)])
        keys=[[(r['dataset'],r['u'],q) for q in r['q']] for r in rows]
        y=np.array([[labels.get(k,orig) for k,orig in zip(key,r['labels'])] for key,r in zip(keys,rows)])
        assert (y==-1).sum()==after['m5'][g]['unknown']
        p={m:np.array([[((r['deterministic'][m]>>j)&1) for j in range(4)] for r in rows]) for m in ('exact','violation','lowest')}
        p['random50']=np.array([r['retained_in_random_draws'] for r in rows])/50
        for m,v in p.items():
            for c in (0.5,1,2):
                known=(y==1)*(1-v)+(y==0)*v*c
                vals=np.stack([(known+(y<0)*func(1-v,v*c)).mean(1) for func in (np.minimum,np.maximum)],axis=1)
                boot=np.quantile(vals[idx].mean(1),[.025,.975],axis=0)
                loss.append([g,m,c,int((y<0).sum()),*vals.mean(0),*boot.flatten()])
                if m=='exact':continue
                d=p['exact']-v
                a,b=now[g,m,str(c)]
                calc=np.array([((y==1)*(-d)+(y==0)*(c*d)+(y<0)*f(-d,c*d)).mean() for f in (np.minimum,np.maximum)])
                assert np.allclose(calc,[a,b],rtol=0,atol=1e-12)
                if c==1 and m=='violation':
                    for i,j in zip(*np.where((y<0)&(d!=0))):
                        impact[keys[i][j]].append((g,abs(d[i,j])*2/(4*n)))
    prefix=['group','method','cost']
    suffix=['lower_q025','upper_q025','lower_q975','upper_q975']
    writecsv(export/f'{tag}-paired.csv',prefix+['prior_lower','prior_upper','lower','upper','width_removed']+suffix,diff)
    writecsv(export/f'{tag}-action.csv',prefix+['unknown_slots','lower','upper']+suffix,loss)
    ranks=[[*k,max(t for g,t in v),len(v),json.dumps(v)] for k,v in impact.items()]
    writecsv(P/f'{tag}-priority.csv',['dataset','u','q','max_width','affected_groups','detail'],sorted(ranks,key=lambda r:-r[3]))
    assert len(impact)+len(labels)==38
    return dict(added_positions=len(labels),prior=fold(before),updated=fold(now),positions_open=len(impact),narrower=sum(x[7]>1e-12 for x in diff),narrower_violation=sum(x[7]>1e-12 and x[1]=='violation' for x in diff),max_width_removed=max(x[7] for x in diff),unknown_slots_before=sum(x['unknown'] for x in base['m5'].values()),unknown_slots_after=sum(x['unknown'] for x in after['m5'].values()))
def run(stage='live'):
    t=time.monotonic()
    data=load(); baseline=ROOT/'baseline.csv';path=REPO/'runs/QARC-NEXT-031'
    base=json.loads((path/'results.json').read_bytes());results={}
    files={}
    if stage=='live':
        s=Store(P/'review.sqlite',data);results['agreement']=s.export(P)
        files['reviewed']=P/'reviewed.csv'
    else:
        files['official']=P/'official.csv'
        writecsv(P/'implication.csv',['dataset','u','q','label'],[[r['dataset'],r['u'],r['q'],1 if r['status']=='ANCESTOR_DERIVED' else r['direct_label']] for r in data])
        files['implication']=P/'implication.csv'
    for tag,f in files.items():
        b=subprocess.check_output([sys.executable,'-I',str(path/'check.py'),str(baseline),'--labels',str(f)])
        (P/f'{tag}-NEXT-031.json').write_bytes(b)
        after=json.loads(b)
        assert base['audio']==after['audio'] and base['legacy']==after['legacy']
        results[tag]=process(base,after,f,P if stage=='live' else HERE,tag)
    text=json.dumps(results,indent=2)
    ((P if stage=='live' else HERE)/'updates.json').write_text(text+'\n',encoding='utf8')
    print(text,flush=True);print('wall_seconds',round(time.monotonic()-t,4))
if __name__=='__main__':run('frozen' if '--official' in sys.argv else 'live')
