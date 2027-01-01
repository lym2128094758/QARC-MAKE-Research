"""QARC structural diagnosis and conservative hierarchy repair.
Input is a JSON record with axis, edges, scores and optional known labels.
The tool never invents labels. It either keeps the prediction, removes a
candidate label, or rejects repair when the evidence is insufficient.
"""
from __future__ import annotations
import argparse,json,gzip,time
from dataclasses import dataclass,asdict
from pathlib import Path
@dataclass
class Violation:
    parent:int; child:int; margin:float; parent_score:float; child_score:float
@dataclass
class RepairResult:
    status:str; original:list[int]; repaired:list[int]; removed:list[int]
    violations:list[dict]; objective:float; reason:str; elapsed_ms:float

def diagnose(scores, edges, selected, tolerance=0.0):
    S=set(selected); out=[]
    for p,c in edges:
        if p in S and c in S and scores[p] + tolerance < scores[c]:
            out.append(Violation(p,c,scores[c]-scores[p]-tolerance,scores[p],scores[c]))
    return out

def repair(scores, edges, selected, known=None, tolerance=0.0, max_remove=1,
           min_margin=0.0, allow_reject=True):
    t=time.perf_counter(); original=list(selected); known=known or {}
    violations=diagnose(scores,edges,original,tolerance)
    if not violations:
        return RepairResult('unchanged',original,original,[],[],0.0,'no structural conflict',(time.perf_counter()-t)*1000)
    # Candidate deletions are only labels participating as children in a violation.
    candidates=sorted({v.child for v in violations if v.margin>=min_margin},
                      key=lambda i:(scores[i],i))
    if not candidates:
        return RepairResult('rejected',original,original,[],[asdict(v) for v in violations],0.0,'margin below threshold',(time.perf_counter()-t)*1000)
    # Search subsets up to max_remove. A candidate is feasible if all violations disappear.
    import itertools
    best=None
    for r in range(1,min(max_remove,len(candidates))+1):
        for sub in itertools.combinations(candidates,r):
            repaired=[i for i in original if i not in sub]
            rem=set(sub)
            if any(v.parent in repaired and v.child in repaired for v in violations): continue
            # Penalise deleting a known-positive label. Unknown labels have no semantic score.
            risk=sum(1000.0 for i in sub if str(i) in known and int(known[str(i)])==1)
            score=r*1_000_000.0 + risk + sum(scores[i] for i in sub)
            key=(score,tuple(sub))
            if best is None or key<best[0]: best=(key,sub,repaired)
        if best is not None: break
    if best is None:
        return RepairResult('rejected',original,original,[],[asdict(v) for v in violations],0.0,'no feasible deletion within budget',(time.perf_counter()-t)*1000)
    _,sub,repaired=best
    if any(str(i) in known and int(known[str(i)])==1 for i in sub):
        return RepairResult('rejected',original,original,[],[asdict(v) for v in violations],0.0,'candidate conflicts with known positive label',(time.perf_counter()-t)*1000)
    return RepairResult('repaired',original,repaired,list(sub),[asdict(v) for v in violations],float(len(sub)),'conservative child deletion',(time.perf_counter()-t)*1000)

def load_record(path):
    p=Path(path)
    with gzip.open(p,'rt',encoding='utf8') if p.suffix=='.gz' else p.open(encoding='utf8') as f:return json.load(f)
def run_batch(asset,output,k=5,budget=0,tolerance=0.0,max_remove=1):
    z=load_record(asset); axis=z['axis'];edges=[tuple(x) for x in z['edges']]; rows=z['rows']; out=[]
    for row in rows:
        order=sorted(range(len(axis)),key=lambda i:(-row['s'][i],i))[:k]
        known=row.get('known',{})
        # Budget is kept explicit. This first conservative mode only removes.
        r=repair(row['s'],edges,order,known,tolerance,max_remove)
        out.append(asdict(r)|{'rank':row.get('rank')})
    Path(output).write_text(json.dumps({'asset':str(asset),'k':k,'budget':budget,'tolerance':tolerance,'results':out},indent=2),encoding='utf8')
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('asset');ap.add_argument('output');ap.add_argument('--k',type=int,default=5);ap.add_argument('--budget',type=int,default=0);ap.add_argument('--tolerance',type=float,default=0);ap.add_argument('--max-remove',type=int,default=1)
    a=ap.parse_args();r=run_batch(a.asset,a.output,a.k,a.budget,a.tolerance,a.max_remove)
    from collections import Counter
    print(json.dumps({'n':len(r),'status':Counter(x['status'] for x in r),'repaired':sum(x['status']=='repaired' for x in r),'rejected':sum(x['status']=='rejected' for x in r)}))
