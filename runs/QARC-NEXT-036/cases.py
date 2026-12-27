"""Post-hoc event-level diagnostics for all observed top-four events."""
import sys, json, csv, itertools
from pathlib import Path
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analysis import OUT,TAU,S,EPS,paths,direct,scores,publish,digest,csvout

def main():
    info=json.loads((OUT/'axis.json').read_bytes())
    axis,names,keys=(info[k] for k in ('mids','names','eval_keys'))
    graph=[(axis.index(a),axis.index(b)) for a,b in info['edges']]
    rain={names.index(x) for x in ('Water','Rain','Raindrop')}
    original=np.load(OUT/'records.npz')
    allscores=np.load(OUT/'logits.npz')
    result=[];unique=[];support=set()
    for model in ['AST','PANNs']:
        raw=allscores[model].astype(float)
        fit=raw[:100]
        raw=raw[100:]
        for method,sig in [('native',expit(raw)),('fit',expit((raw-fit.mean())/fit.std()))]:
            s=scores(sig)
            q=np.argsort(-s,axis=1,kind='stable')[:,:4]
            allhits=set();nonrain=set();nr_rows=0;positive_rows=0
            for j,t in enumerate(TAU):
                tau=round(S*t)
                d,k,out=direct(s,q,graph,tau)
                assert np.array_equal(k,original[f'{model}-{method}-top4-{j}'][:,1])
                for i in np.flatnonzero(k):
                    uid=keys[i]
                    allhits.add(uid)
                    positive_rows+=1
                    sel=q[i]
                    if not rain.intersection(sel):
                        nonrain.add(uid)
                        support.add(uid)
                        nr_rows+=1
                    feas=[(z,v[i]) for z,f,v in out if f[i]]
                    cost=min(len(z) for z,v in feas)
                    opt=[(z,v) for z,v in feas if len(z)==cost]
                    assert cost>=2
                    for z,v in opt:
                        assert all(v[b]-v[a]<=EPS for a,b in graph)
                        assert set(np.where(v[sel]!=s[i,sel])[0])==set(z)
                        assert max(abs(v[p]-s[i,p]) for p in range(len(v)) if p not in sel)<=tau
                    necessary=[]
                    for edge in graph:
                        rm=[e for e in graph if e!=edge]
                        if not direct(s[i:i+1],q[i:i+1],rm,tau,True)[1][0]:
                            necessary.append([names[x] for x in edge])
                    bad=[]
                    for chain in paths(graph):
                        a,b=chain[0],chain[-1]
                        gap=s[i,b]-s[i,a]-EPS*(len(chain)-1)-tau*((a not in sel)+(b not in sel))
                        if gap>0:
                            bad.append(dict(path=[names[x] for x in chain],gap=gap/S,editable_endpoints=[names[x] for x in (a,b) if x in sel]))
                    result.append(dict(model=model,mapping=method,tau=t,uid=uid,no_rain=not bool(rain.intersection(sel)),
                            query=[names[x] for x in sel],before_36=(s[i]/S).tolist(),raw_logits_36=raw[i].tolist(),
                            conflicts=bad,necessary_edges=necessary,min_edits=cost,
                            solutions=[dict(edited=[names[sel[x]] for x in z],after_36=(v/S).tolist()) for z,v in opt]))
            unique.append(dict(model=model,mapping=method,rows=positive_rows,unique_recordings=len(allhits),outside_rows=nr_rows,
                               outside_unique=len(nonrain),outside_keys=sorted(nonrain)))
    publish(OUT/'top4_audit.json',dict(unique=unique,all_models_outside=len(support),records=result))
    print(unique,'outside union',len(support))
    for row in result:
        if row['no_rain'] and row['tau']==.15:
            print(row['uid'],row['query'],row['min_edits'],[z['edited'] for z in row['solutions']],row['necessary_edges'])
if __name__=='__main__':main()
