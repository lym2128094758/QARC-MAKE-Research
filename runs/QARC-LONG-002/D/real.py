"""Test the two-endpoint candidate screen on actual archived integer scores."""
import sys,time,subprocess,platform,datetime
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'QARC-NEXT-018'))
from inputs import *
def decide(s,q,edges,t,fast):
    Q=set(q)
    def scan(v,bg):
        l=[max(0,x-t) for x in s];h=[min(S,x+t) for x in s];a=list(range(len(s)))
        if not bg:
            for j in q:l[j]=h[j]=s[j]
        if v is not None:l[v]=0;h[v]=S
        for i,j in edges:
            if h[i]+EPS<h[j]:a[j]=a[i];h[j]=h[i]+EPS
        return next(((a[i],i) for i,x in enumerate(l) if x>h[i]),None)
    if scan(None,True):return 0,0,0
    p=scan(None,False)
    if not p:return 1,0,0
    candidates=sorted(Q.intersection(p)) if fast else q
    for j,v in enumerate(candidates):
        if not scan(v,False):return 1,0,j+1
    return 1,1,len(candidates)
def run():
    version=subprocess.check_output(['git','log','-1','--format=%H','--','real.py'],cwd=D,text=True).strip()
    out=[]
    for ds in ['common','coco']:
        ids,x,_=scores(ds,'vit');axis,E=graph(ds)
        q=np.array(queries(ds,'vit')['fixed_vit',4]) if ds=='common' else np.lexsort((np.broadcast_to(np.argsort(np.argsort(axis)),x.shape),-x),axis=1)[:,:4]
        ref=bytes.fromhex(read(D/'grid'/f'{ds}-budget-10-20-0-4.json')['bits'])
        extra=[]
        for r,(s,v,flag) in enumerate(zip(x,q,ref,strict=True)):
            a=s.tolist();b=v.tolist();times={};ans={}
            for fast in ((True,False) if r%2 else (False,True)):
                start=time.perf_counter_ns();ans[fast]=decide(a,b,E,S//5,fast)
                times[fast]=time.perf_counter_ns()-start
            assert ans[True][:2]==ans[False][:2]==(int(bool(flag&2)),int(bool(flag&4)))
            extra.append([token(ds,ids[r]),*ans[True],ans[False][2],times[True],times[False]])
        print(ds,len(ids),'K',sum(a[2] for a in extra),'calls and seconds',sum(a[3] for a in extra),sum(a[4] for a in extra),sum(a[5] for a in extra)/1.e9,sum(a[6] for a in extra)/1.e9,flush=True)
        out.extend([[ds,version,*a] for a in extra])
    with gzip.open(D/'real.csv.gz','wt',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('dataset commit key D K p2_calls enum_calls p2_ns enum_ns'.split());w.writerows(out)
if __name__=='__main__':run()
