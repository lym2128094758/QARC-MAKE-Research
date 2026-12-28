"""Rebuild per-label slope system; independently minimize certificate size by MILP."""
from pathlib import Path
import csv,hashlib,json,tempfile,sys
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError()
def independent():
    files=json.loads((H/'summary.json').read_text())['hashes']
    for name,h in files.items():
        assert hashlib.sha256(((H if name=='schedule.py' else H.parent)/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h
    past=json.loads((H.parent/'QARC-NEXT-049/problem.json').read_bytes())
    new=json.loads((H.parent/'QARC-NEXT-052/label-need.json').read_bytes())
    C=[];B=[]
    for g in past['groups']:
        for cost in [1,2,4,8,16]:
            C.append(4*g['pos']+cost*(g['neg']+sum(g['coeff'])))
            B.append([-(4+cost)*x for x in g['coeff']]+[0]*343)
    idx=[];rules={}
    with (H.parent/'QARC-NEXT-052/new-labels.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['axis']=='old601':
                task=(r['key'],int(r['node']))
                if task not in idx:idx.append(task)
                rules.setdefault(r['rule'],[0]*373)[idx.index(task)+30]=int(r['withdraw_diff'])
    for k,v in rules.items():
        C.append(4*(new['old601/'+k]['known']-sum(v)));B.append([8*x for x in v])
    return np.array(C),np.array(B)

def verify(C,B,d):
    Y=np.array(list(map(int,d['Y'])));assert set(Y)<=set([0,1]) and d['simulated_only']
    V=C+B@Y;sig=np.sign(V);assert list(sig)==d['signs']
    ab=np.abs(B);pos=np.maximum(B,0)-B*Y;neg=B*Y-np.minimum(B,0)
    # Missing tasks may move a positive total down by at most V-1, negative up by -V-1.
    M=np.vstack([neg[sig>=0],pos[sig<=0]])
    limit=np.r_[np.maximum(V[sig>=0]-1,0),np.maximum(-V[sig<=0]-1,0)]
    sol=milp(-np.ones(373),integrality=np.ones(373),bounds=Bounds(0,1),
             constraints=LinearConstraint(M,ub=limit),options=dict(mip_rel_gap=0))
    assert sol.success and abs(sol.fun+373-len(d['oracle']))<1e-7 and sol.mip_gap==0
    for method in ['oracle','shared','random']:
        ids=d[method];assert len(ids)==len(set(ids)) and all(0<=i<373 for i in ids)
        free=np.ones(373,dtype=int);free[ids]=0
        assert (M@free<=limit).all()
        # A minimum certificate must fail after deletion of any single task.
        if method=='oracle':assert ((M@free-limit)[:,None]+M[:,ids]>0).any(axis=0).all()
        else:
            free[ids[-1]]=1;assert (M@free>limit).any()
    return True

def test_admin():
    sys.path.insert(0,str(H));import schedule as s
    forms,_=s.source()
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'forms.json';a=Path(td)/'votes.json'
        f.write_text(json.dumps(forms))
        def run(v):
            a.write_text(json.dumps(v));return s.admin(f,a)
        assert run({})['pending']==373
        z=run({0:{'A':'1'},1:{'A':'1','B':'0'},2:{'A':'?','B':'D','C':'1'},3:{'A':'0','B':'0'}})
        assert z['finalized']==2 and '2' not in z['priority'] and '3' not in z['priority']
        assert run({i:{'A':'1','B':'1'} for i in range(373)})['stop_sign_only']
        for bad in [{0:{'C':'1'}},{373:{}},{0:{'A':'bad'}},{0:{'A':'1','B':'1','C':'0'}}]:
            try:run(bad)
            except ValueError:continue
            raise AssertionError('accepted invalid votes')
        forms[0]['constant']+=1
        f.write_text(json.dumps(forms))
        try:run({})
        except ValueError:pass
        else:raise AssertionError('accepted altered form')
        forms[0]['constant']-=1
        f.write_text(json.dumps(forms))
        a.write_text('{"0":{},"0":{}}')
        try:s.admin(f,a)
        except ValueError:return
        raise AssertionError('accepted duplicate task')

if __name__=='__main__':
    C,B=independent()
    data=list(map(json.loads,(H/'simulation.jsonl').read_text().splitlines()))
    assert len(data)==90 and all(verify(C,B,d) for d in data)
    d=data[0];d['oracle']=d['oracle'][:-1]
    try:verify(C,B,d)
    except AssertionError:pass
    else:raise AssertionError('truncated certificate accepted')
    test_admin()
    print('PASS 90 simulated scenarios, 270 valid certificates, 90 optimal sizes checked by MILP, truncated certificate rejected, administrator guard tests passed')
