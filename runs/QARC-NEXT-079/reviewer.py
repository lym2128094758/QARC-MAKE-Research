"""Cross-stage reverse audit. Python standard library. Does not load models or annotations."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import combinations
from math import lcm
import csv,json,gzip,hashlib,functools
if not __debug__:raise RuntimeError('assertions required')
H=Path(__file__).resolve().parent;R=H.parent
def path(i,f):return R/f'QARC-NEXT-{i:03d}'/f
def obj(i,f):return json.loads(path(i,f).read_bytes())
def rows(i,f):
    with path(i,f).open(encoding='utf-8-sig') as s:yield from csv.DictReader(s)
def jrows(i,f):
    with path(i,f).open(encoding='utf8') as s:yield from map(json.loads,s)
def hashdata(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def dots(A,w):
    scale=lcm(*(x.denominator for x in w));p=[int(x*scale) for x in w]
    assert len(A)==len(w) and min(p)>=0 and sum(p)==scale
    return [F(sum(k*(a^b).bit_count() for a,k in zip(A,p)),scale) for b in A]
def triage():
    used=Counter();four=set();allclasses=Counter()
    for rank,stage,filename in [(2,71,'flow.jsonl'),(3,73,'sparse.jsonl')]:
        queue=iter(jrows(stage,filename))
        for n in range(5 if rank==2 else 6,9):
            stream=jrows(68,'small.jsonl') if n==5 else jrows(70,f'n{n}r{rank}.jsonl')
            for line,x in enumerate(stream):
                A=x['a'];m=len(A)
                if x.get('optional',n)!=n or A[0].bit_count()!=rank:continue
                y=next(queue);assert (y['n'],y['line'])==(n,line)
                bounds=[sum((a^b).bit_count() for b in A) for a in A]
                u=F(max(bounds),m)
                v=min(dots(A,list(map(F,x['q']))));w=max(dots(A,list(map(F,x['p']))))
                assert v==w==F(x['lo'])==F(x['hi'])<=u==F(x['u'])
                assert (u==v)==(x['status']=='optimal-uniform')
                assert (len(set(bounds))==1)==x['constant']
                if n==5:
                    assert (u==v)==x['constant']
                    if u==v:four.add((m,tuple(sorted(sum(a>>i&1 for a in A) for i in range(n)))))
                if rank==2:
                    assert ('cut' in y)==(u>v)
                    if 'q' in y:
                        weights={(1<<i)|(1<<j):F(b) for i,j,b in y['q']}
                        assert set(weights)<=set(A) and set(dots(A,[weights.get(a,F(0)) for a in A]))=={v}
                    else:
                        # Fractional demand recovered by solving z_u+z_v=1 on spanning sets.
                        # Bipartite demand balance follows from summing degrees on either side.
                        C=set(y['cut']);N=set();U=set(range(n));g=defaultdict(set)
                        for a,s in zip(A,bounds):
                            i,j=[z for z in range(n) if a>>z&1]
                            g[i].add(j);g[j].add(i)
                            if s==max(bounds):
                                if i in C:N.add(j)
                                if j in C:N.add(i)
                        z={}
                        while U:
                            root=min(U);even={root};odd=set()
                            while True:
                                eo=set.union(*(g[i] for i in even));oe=set.union(*(g[i] for i in eo))
                                if (odd,even)==(eo,oe):break
                                even,odd=oe,eo
                            U-=even|odd
                            for i in even:z[i]=F(len(odd),len(even)+len(odd))
                            for j in odd:z[j]=F(len(even),len(even)+len(odd))
                        assert C<=set(range(n)) and sum(z[i] for i in C)>sum(z[i] for i in N)
                elif y['kind']=='constant':assert x['constant']
                elif y['kind']=='equal':
                    weights=[F(0)]*m
                    for j,t in y['pairs']:weights[j]+=F(t)
                    assert set(dots(A,weights))=={u} and u==v
                else:
                    # Convert the signed separation certificate into an actual strict
                    # improvement, with an explicitly safe rational step.
                    delta=[F(0)]*m
                    for j,t in y['pairs']:delta[j]+=F(t);delta[0]-=F(t)
                    deriv=[sum(d*(a^b).bit_count() for d,b in zip(delta,A)) for a in A]
                    step=min([F(-1,m)/d for d in delta if d<0]+[(u-F(s,m))/d for s,d in zip(bounds,deriv) if d>0])/2
                    new=[F(1,m)+step*d for d in delta]
                    assert step>0 and v<=max(dots(A,new))<u
                    used['constructive_improvements']+=1
                used[f'rank_{rank}']+=1
        assert next(queue,None) is None
    assert four=={(10,(4,4,4,4,4)),(5,(2,2,2,2,2)),(6,(2,2,2,3,3))}
    return dict(used)

def forest_state(k,graph):
    g=[set() for i in range(k)]
    for a in graph:
        i,j=[i for i in range(k) if a>>i&1]
        g[i].add(j);g[j].add(i)
    seen={};cyclic=False
    for i in range(k):
        if i in seen:continue
        seen[i]=0;stack=[(i,-1)]
        while stack:
            u,p=stack.pop()
            for v in g[u]-{p}:
                if v in seen:
                    if seen[u]==seen[v]:return 'nonbip'
                    cyclic=True
                else:seen[v]=1-seen[u];stack.append((v,u))
    return 'bip' if cyclic else 'forest'

def mincover(edges):
    @functools.cache
    def branch(E):
        if not E:return (0,)
        u=E[0]&-E[0];v=E[0]^u
        options={j|q for j in (u,v) for q in branch(tuple(e for e in E if not e&j))}
        t=min(map(int.bit_count,options))
        return tuple(q for q in options if q.bit_count()==t)
    return branch(tuple(sorted(edges)))

def source():
    stats=Counter();manifest=obj(76,'manifest.json')
    allowed={'QARC-NEXT-'+str(i).zfill(3) for i in [3,6,10,38,45,50,75]}|{'QARC-NEXT-007B'}
    for fn,h in manifest['public'].items():
        assert Path(fn).parts[0] in allowed and '..' not in Path(fn).parts
        p=R/fn
        data=p.read_bytes()
        if p.suffix in ['.json','.csv']:
            data=data.replace(b'\r\n',b'\n')
            assert hashlib.sha256(data.replace(b'\n',b'\r\n').replace(b'\r\n',b'\n')).hexdigest()==h
        assert hashlib.sha256(data).hexdigest()==h
        stats['manifest_checks']+=1
    V=iter(rows(75,'vectors.csv'));implicit=iter(rows(72,'implicit.csv'));Y=iter(rows(75,'rows.csv'))
    grouped=Counter();keys={};S=25*2**40
    games=obj(75,'games.json')
    for stage in (45,50):
        axes=obj(stage,'graphs.json');arcs={}
        for axis,(ids,edges) in axes.items():
            outgoing=defaultdict(list)
            for u,v in edges:outgoing[u].append(v)
            arcs[axis]=[]
            for root in outgoing.copy():
                visited={root};stack=[(root,0)]
                for i,l in stack:
                    for j in outgoing[i]:
                        if j in visited:continue
                        visited.add(j);stack.append((j,l+1));arcs[axis].append((root,j,(l+1)*(S//10)))
        with gzip.open(path(stage,'contracts.gz')) as f:
            for index,v in enumerate(map(json.loads,f)):
                s=v['s'];axis=v['axis'];ref=f'{stage:03d}-{index}'
                keys[ref]=(stage,v['key'])
                grouped[f'{stage:03d}',v['group'] if stage==45 else 'all',axis,v['model']]+=1
                ids=axes[axis][0]
                rank=sorted(range(len(s)),key=lambda i:(-s[i],ids[i]))
                z=next(V);assert z['ref']==ref and z['scores_sha256']==hashdata(s) and z['top6']=='.'.join(map(str,rank[:6]))
                offending=[(i,j,s[j]-s[i]-cost) for i,j,cost in arcs[axis] if s[j]>s[i]+cost]
                for k in (5,8,16,32):
                    ix={v:1<<i for i,v in enumerate(rank[:k])};forced=0;weak=set()
                    for i,j,g in offending:
                        assert g<=2*(S//5)
                        if g>S//5:forced|=ix.get(i,0)|ix.get(j,0)
                        elif i in ix and j in ix:weak.add(ix[i]|ix[j])
                    residual=[z for z in weak if not z&forced]
                    scope=forest_state(k,residual);a=next(implicit)
                    assert (int(a['stage']),int(a['index']),int(a['k']),a['scope'])==(stage,index,k,scope)
                    fam=[forced|w for w in mincover(residual)]
                    stats[scope]+=1;stats['max_actions']=max(stats['max_actions'],len(fam))
                    U=max(sum((x^y).bit_count() for y in fam) for x in fam)
                    if scope!='forest':
                        assert len(fam)<=8
                        dual=next(Z for size in range(1,len(fam)+1) for Z in combinations(sorted(fam),size)
                                  if min(sum((x^y).bit_count() for y in Z) for x in fam)*len(fam)==U*size)
                        print('irregular_scope',ref,k,scope,'actions',len(fam),'uniform_opt',str(F(U,k*len(fam))),'dual_equal_on',dual)
                    if scope!='nonbip':
                        X,Z=int(a['A']),int(a['B']);assert X in fam and Z in fam
                        assert all((t^X).bit_count()+(t^Z).bit_count()==(X^Z).bit_count() for t in fam)
                        assert F((X^Z).bit_count(),2*k)==F(a['optimum'])
                        assert F(U,len(fam)*k)==F(a['optimum'])
                        if scope=='forest':
                            assert len(fam)==int(a['actions'])
                            # Compute uniform without building pairwise matrix.
                            d=[sum(t>>j&1 for t in fam) for j in range(k)]
                            assert F(max(sum(len(fam)-z if t>>j&1 else z for j,z in enumerate(d)) for t in fam),k*len(fam))==F(a['uniform'])
                    if k==5:family5=sorted(fam)
                for k in (5,6):
                    for b in range(4):
                        row=next(Y);assert (row['ref'],int(row['k']),int(row['b']))==(ref,k,b)
                        assert (row['axis'],row['cohort'],row['model'])==(axis,v['group'],v['model'])
                        G=games[row['game']];A=G['A']
                        if b==0 and k==5:assert A==family5
                        cols=[sum((x&y).bit_count() for y in A) for x in A]
                        assert (len(set(cols))==1)==bool(int(row['constant']))
                        assert (F(row['optimal']),F(row['uniform']),F(row['gap']))==(F(G['opt']),F(G['u']),F(G['gap']))
                        stats['link_checks']+=1
    assert next(Y,None)==next(V,None)==next(implicit,None)==None
    assert len(set(keys.values()))==manifest['unique_domain_ids']==manifest['unique_byte_hashes']
    assert len(keys)==manifest['vectors']
    for g in manifest['groups']:
        assert grouped.pop(tuple(g[t] for t in ('stage','split','axis','model')))==g['rows']
        labels,arcs=obj(int(g['stage']),'graphs.json')[g['axis']]
        assert hashdata(labels)==g['axis_sha256'] and hashdata(arcs)==g['edges_sha256']
    assert not grouped
    stats['source_keys']=len(set(keys.values()))
    return dict(stats)
if __name__=='__main__':
    print('certificate audit',triage(),flush=True)
    print('source audit',source(),flush=True)
