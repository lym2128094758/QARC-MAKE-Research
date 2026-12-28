"""Independent certificate check. Standard library only; no solver and no replay imports."""
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter,deque
from itertools import product,combinations
import json,csv,gzip,hashlib
D=Path(__file__).resolve().parent; R=D.parent
S=25*2**40; E=S//10; T=S//5
if not __debug__:raise RuntimeError('assertions required')
def doc(p):return json.loads(p.read_bytes())
def read(p):return csv.DictReader(p.open(encoding='utf8'))
def series(p):
    with gzip.open(p) as f:yield from map(json.loads,f)
def audit_game(g):
    k=g['k'];A=g['A'];p=list(map(Q,g['p']))
    q={int(y):Q(w) for y,w in g['q'].items()}
    assert sum(p)==sum(q.values())==1 and min(p)>=0 and min(q.values())>=0
    assert max(q)<1<<k and min(q)>=0
    upper=max(sum((a^b).bit_count()*w for a,w in zip(A,p)) for b in A)
    uniform=max(sum((a^b).bit_count() for a in A) for b in A)
    assert Q(uniform,k*len(A))==Q(g['u']) and Q(g['gap'])==Q(g['u'])-Q(g['opt'])
    loss=lambda a,y:k-(a^y).bit_count()
    base={y:min(loss(a,y) for a in A) for y in q}
    lower=min(sum(v*(loss(a,y)-base[y]) for y,v in q.items()) for a in A)
    assert upper==lower==k*Q(g['opt'])
def paths(n,edges):
    child=[[] for _ in range(n)]
    for i,j in edges:child[i].append(j)
    for root in range(n):
        queue=deque([(root,0)]);seen={root}
        while queue:
            x,d=queue.popleft()
            for y in child[x]:
                if y not in seen:
                    yield root,y,d+1
                    seen.add(y);queue.append((y,d+1))
def check_roles(q,s,P):
    # Different formulation: roles encoded as independent coordinate slabs and bitsets.
    k=len(q);index={j:i for i,j in enumerate(q)}
    allr=(1<<k)-1
    need=[0]*(1<<k)
    rules=[]
    for a,c,h in P:
        gap=s[c]-s[a]-h*E
        if gap<=0:continue
        assert gap<=2*T
        bits=[1<<index[u] for u in (a,c) if u in index]
        uncovered=gap-(2-len(bits))*T
        if uncovered>0:rules.append((sum(bits),1+int(uncovered>T)))
    for m in range(1<<k):
        need[m]=min((z.bit_count() for z in range(1<<k) if not m&z and all(z&pair or (m&pair).bit_count()>=d for pair,d in rules)),default=7)
    return need,rules
def check_x(s,q,edges,m,z,x):
    assert all(0<=w<=S for w in x)
    assert all(x[v]-x[u]<=E for u,v in edges)
    assert all(abs(x[i]-s[i])<=T for i in range(len(s)) if i not in q)
    assert all(z>>j&1 or abs(x[i]-s[i])<=(T if m>>j&1 else 0) for j,i in enumerate(q))
def witness(s,q,edges,m,z):
    x=[max(0,v-T) for v in s]
    for j,i in enumerate(q):
        if z>>j&1:x[i]=0
        elif not (m>>j&1):x[i]=s[i]
    for _ in range(len(s)):
        before=x[:]
        for u,v in edges:x[u]=max(x[u],x[v]-E)
        if x==before:break
    else:raise ValueError('non-convergent witness')
    check_x(s,q,edges,m,z,x)
    return x
def verify():
    games=doc(D/'games.json');rows=iter(read(D/'rows.csv'));roles=iter(series(D/'roles.jsonl.gz'))
    examples={(x['row']['ref'],x['row']['k'],x['row']['b']):x for x in series(D/'examples.jsonl.gz')}
    for g in games.values():audit_game(g)
    ref66=doc(R/'QARC-NEXT-066/result.json')
    counts=Counter();types=Counter();fail=set();checked=0;witnesses=0
    for stage in ['045','050']:
        src=R/('QARC-NEXT-'+stage)
        graphs=doc(src/'graphs.json');P={axis:list(paths(len(ids),edges)) for axis,(ids,edges) in graphs.items()}
        ref=iter(r for r in read(R/'QARC-NEXT-051'/(stage+'-marginal.csv')) if r['k']=='5')
        for i,v in enumerate(series(src/'contracts.gz')):
            s=v['s'];ids,edges=graphs[v['axis']];counts['vectors']+=1;tag=f'{stage}-{i}'
            for k in (5,6):
                rec=next(roles);q=rec['q']
                assert rec['ref']==tag and rec['k']==k
                assert q==sorted(range(len(ids)),key=lambda j:(-s[j],ids[j]))[:k]
                need,rules=check_roles(q,s,P[v['axis']])
                assert need==[rec['feasible'][str(m)].bit_count() for m in range(1<<k)]
                assert all(not (int(m)&z) and all(z&pair or (int(m)&pair).bit_count()>=d for pair,d in rules) for m,z in rec['feasible'].items())
                for b in range(4):
                    h=next(rows);checked+=1
                    assert (h['ref'],int(h['k']),int(h['b']))==(tag,k,b)
                    g=games[h['game']]
                    r=min(m.bit_count() for m,c in enumerate(need) if c<=b)
                    A=[m for m,c in enumerate(need) if c<=b and m.bit_count()==r]
                    assert g['k']==k and g['A']==A and [g['u'],g['opt'],g['gap']]==[h['uniform'],h['optimal'],h['gap']]
                    assert int(h['m'])==len(A) and int(h['r'])==r
                    n=sum(len({a>>j&1 for a in A})>1 for j in range(k))
                    assert int(h['n'])==n
                    fixed=sum(1<<j for j in range(k) if not need[((1<<k)-1)^(1<<j)])
                    assert int(h['fixed_mask'])==fixed and int(h['singleton_mask'])==((1<<k)-1 if b else fixed)
                    assert int(h['hidden'])==int(int(h['singleton_mask'])==(1<<k)-1 and r>0)
                    if k==5:
                        z=next(ref)
                        assert z['key']==v['key'] and int(z['index'])==i and int(z['b'])==b
                        assert r==int(z['r']) and len(A)==int(z['lower'])==int(z['upper'])
                        assert abs(Q(z['uniform_norm'])-Q(g['u']))<Q(1,10**7) and abs(Q(z['minimax_norm'])-Q(g['opt']))<Q(1,10**7)
                        assert bool(int(z['improve']))==bool(Q(g['gap']))
                        counts.update(conditions=1,multiple=int(len(A)>1),five=int(n==5),five_fail=int(Q(g['gap'])>0))
                        if Q(g['gap']):fail.add(tag)
                        if n==5:types[h['shape']]+=1
                    if Q(g['gap']) or n==6 and not int(h['constant']):
                        case=examples.pop((tag,k,b))
                        assert case['q']==q and [z['mask'] for z in case['witness']]==A
                        for item in case['witness']:
                            m,z=item['mask'],item['edit']
                            assert rec['feasible'][str(m)]==z and z.bit_count()<=b
                            x=witness(s,q,edges,m,z)
                            assert [x[j] for j in q]==item['scores']
                            assert hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()==item['full_sha256']
                            witnesses+=1
        assert next(ref,None) is None
    counts['affected_vectors']=len(fail)
    assert not examples and next(rows,None) is None and next(roles,None) is None
    assert dict(counts)==ref66['replay']
    assert types==Counter({'.'.join(map(str,row['masks'])):row['conditions'] for row in ref66['classes'] if row['conditions']})
    print('PASS',dict(counts),'checked',checked,'games',len(games),'witnesses',witnesses)
    for x in doc(D/'trees.json'):
        audit_game(x['game'])
        s=x['s'];q=x['query'];edges=x['edges']
        need,_=check_roles(q,s,list(paths(len(s),edges)))
        assert set(map(int,x['feasible']))=={m for m,v in enumerate(need) if v<=x['b']}
        for mask,w in x['feasible'].items():check_x(s,q,edges,int(mask),w['E'],w['x'])
    print('PASS constructed trees and forests')
if __name__=='__main__':verify()
