"""Paired cluster calculations from published bitsets. Does not require model data."""
from engine import *
from bundle import packages
from collections import defaultdict
from scipy.stats import t
from io11 import csv_out
import zipfile
def primary_stats(group,ch):
    # The integer differences for one image across all seeds remain together.
    mat=np.stack(ch)
    m,n=mat.shape
    v=mat.sum(axis=0,dtype=np.int64)
    observed=v.sum()
    avg=v.mean()/m
    active=v[v!=0]
    a=rng('sign',plan['stat_seed'],'|'.join(group))
    extreme=0
    if not len(active):p=1.
    else:
        for begin in range(0,9999,250):
            signed=(2*a.integers(2,size=(min(250,9999-begin),len(active)),dtype=np.int8)-1)@active
            extreme+=int((np.abs(signed)>=abs(observed)).sum())
        p=(extreme+1)/10000
    a=rng('boot',plan['stat_seed'],'|'.join(group))
    sims=np.concatenate([v[a.integers(n,size=(100,n),dtype=np.int32)].mean(axis=1)/m for _ in range(20)])
    lo,hi=np.quantile(sims,[.025,.975])
    effect=avg/(v.std(ddof=1)/m) if v.std()>0 else None
    return dict(units=n,seeds=m,units_changed=len(active),paired_KN=avg,CI_low=lo,CI_high=hi,dz=effect,p_raw=p,
                seed_variance=float(mat.mean(axis=1).var(ddof=1)),unit_variance=float((v/m).var(ddof=1)),interaction_ms=float(np.mean((mat-mat.mean(axis=1,keepdims=True)-mat.mean(axis=0,keepdims=True)+mat.mean())**2)))
def analyse():
    groups=defaultdict(list);changes=defaultdict(list);rows=[];series=[];stats=[];registry=[];paired={}
    labels=['dataset','model','method','track','tau']
    with zipfile.ZipFile(H/'shards.zip') as z:
        for name,chk in packages():
            raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==z.read(chk).decode().strip()
            o=json.loads(gzip.decompress(raw));assert o['exit_status']=='PASS'
            registry.append({k:serial(v) if type(v) in [dict,list] else v for k,v in o.items() if k not in ['keys','cells']})
            ds=o['dataset'];m=o['model'];f=o['method'];s=o['seed'];n=o['sample_count']
            if f=='base':
                assert abbreviated(o['keys'])==o['dataset_hash']['keys'] and len(set(o['keys']))==n
                if ds in paired:assert o['keys']==paired[ds]
                paired[ds]=o['keys'];base={}
            for r in o['cells']:
                q=r['track'];tau=r['tau']
                d,k,inf=[unpacked(b,n) for b in r['bits']]
                if f=='base':base[q,tau]=d,k,inf
                left,right,_=base[r['ref'],tau]
                expected=[int(y.sum()) for y in [d,k,inf,d&left,d&~left,~d&left,right&~k,k&~right,k&~left]]
                assert expected==[r[t] for t in ('D','K','infeasible','common_D','enter_D','exit_D','lost','new','new_from_entry')]
                assert not (k&~d).any() and not (d&inf).any()
                assert r['common_delta_K']==int((k&left).sum()-(right&d).sum())
                if f=='random':assert np.array_equal(d,left)
                if f=='delete':assert not (left&~d).any() and not (left&~right&k).any()
                rates=dict(DN=d.mean(),KN=k.mean(),KD=k.sum()/d.sum() if d.any() else None,baseline_KN=right.mean(),
                     delta_KN=(int(k.sum())-int(right.sum()))/n,relative_KN=float(k.sum()/right.sum()-1) if right.any() else None,
                     delta_KD=k.sum()/d.sum()-right.sum()/left.sum() if d.any() and left.any() else None,
                     common_delta=r['common_delta_K']/r['common_D'] if r['common_D'] else None)
                out=dict(dataset=ds,model=m,method=f,seed=s,**{a:b for a,b in r.items() if a!='bits'},**rates,
                         fold_or_draw=o.get('fold_or_draw'),run_id=o['run_id'],commit=o['git_commit'])
                rows.append(out)
                if f=='base':continue
                key=ds,m,f,q,tau;groups[key].append(out)
                if tau==20:changes[key].append(k.astype(np.int8)-right.astype(np.int8))
    for key,entries in groups.items():
        data=dict(zip(labels,key));m=len(entries)
        assert [r['seed'] for r in entries]==seeds[:m]
        var={'delete':'graph_sha','random':'query_sha'}.get(key[2],'fold_or_draw')
        unique=len(set(r[var] for r in entries))
        assert unique==m
        for lim in [5,10,20,30]:
            if lim>m:continue
            sub=entries[:lim]
            for metric in ('KD','KN','DN','delta_KD','delta_KN','relative_KN','common_delta','D','K','lost','new','enter_D','exit_D','new_from_entry','infeasible'):
                v=[(r[metric],r['seed']) for r in sub if r[metric] is not None]
                n=len(v)
                a=np.array([u[0] for u in v])
                mean=float(a.mean()) if n else None
                sd=float(a.std(ddof=1)) if n>1 else None
                h=t.ppf(.975,n-1)*sd/math.sqrt(n) if n>1 else None
                series.append(dict(**data,metric=metric,prefix=lim,n=n,na=lim-n,failures=0,mean=mean,sd=sd,
                    median=float(np.median(a)) if n else None,min=min(v)[0] if n else None,max=max(v)[0] if n else None,
                    min_seed=min(v)[1] if n else None,max_seed=max(v)[1] if n else None,
                    t_lo=mean-h if n>1 else None,t_hi=mean+h if n>1 else None,
                    below=int((a<0).sum()),equal=int((a==0).sum()),above=int((a>0).sum()),
                    loo_min=(a.sum()-max(a))/(n-1) if n>1 else None,loo_max=(a.sum()-min(a))/(n-1) if n>1 else None))
        if key[-1]==20:
            delta=np.array([r['delta_KN'] for r in entries])
            stats.append(dict(**data,**primary_stats(tuple(map(str,key)),changes[key]),baseline_KN=entries[0]['baseline_KN'],
                rel=delta.mean()/entries[0]['baseline_KN'] if entries[0]['baseline_KN']>0 else None,
                min_delta=delta.min(),max_delta=delta.max(),seed_below=int((delta<0).sum()),seed_equal=int((delta==0).sum()),seed_above=int((delta>0).sum()),
                distinct_random_inputs=unique,unique_state_counts=len({(r['D'],r['K']) for r in entries})))
    last=0.
    for i,r in enumerate(sorted(stats,key=lambda v:v['p_raw'])):
        last=max(last,min(1.,r['p_raw']*(len(stats)-i)));r['p_holm']=last
    csv_out(H/'06_多随机种子原始结果.csv',rows);csv_out(H/'registry.csv',registry)
    csv_out(H/'seeds.csv',series);csv_out(H/'paired.csv',stats)
    # Same factor assignment across models for paired conditions.
    block=defaultdict(set)
    for r in rows:
        var={'delete':'graph_sha','random':'query_sha'}.get(r['method'],'fold_or_draw')
        if r[var]:block[r['dataset'],r['seed'],r['method'],r['track'],r['tau']].add(r[var])
    assert all(len(v)==1 for v in block.values())
    summary=dict(shards=len(registry),cells=len(rows),new_cells=sum(r['method']!='base' for r in rows),evaluations=sum(r['N'] for r in rows),new_evaluations=sum(r['N'] for r in rows if r['method']!='base'),
        units={d:len(v) for d,v in paired.items()},primary_contrasts=len(stats),seed_intervals=len(series),paired_assignment_blocks=len(block),
        largest_delta=max(abs(r['paired_KN']) for r in stats),primary_Holm_below_05=sum(r['p_holm']<.05 for r in stats),
        primary_both_signs=sum(r['seed_below']>0 and r['seed_above']>0 for r in stats),primary_invariant_counts=sum(r['unique_state_counts']==1 for r in stats))
    dump(H/'summary.json',summary);print(summary)
if __name__=='__main__':analyse()
