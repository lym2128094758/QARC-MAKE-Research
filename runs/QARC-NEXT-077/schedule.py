"""Offline administrator companion. No image, source linkage, voter log or vote database access."""
import csv,hashlib,json,random,sys,time,platform
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from fractions import Fraction as F
H=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')

def freeze(forms):
    # Integer coordinates. All forms in this campaign have quarter-unit coefficients.
    def units(v):
        z=F(str(v))*4
        if z.denominator!=1:raise ValueError('non-quarter form')
        return int(z)
    if len(forms)!=53:raise ValueError('unexpected comparison count')
    out=[]
    for f in forms:
        t={i:(units(a),units(b)) for i,(a,b) in f['terms'].items() if a!=b}
        if len(t)!=len(f['terms']) or f['scale']<=0:raise ValueError('degenerate term or denominator')
        out.append((units(f['constant']),t,4*f['scale'],f['method']))
    if len({i for c,t,d,g in out for i in t})!=373:raise ValueError('task mismatch')
    return out

def source():
    r=H.parent
    files=[r/'QARC-NEXT-049/problem.json',r/'QARC-NEXT-052/label-need.json',r/'QARC-NEXT-052/new-labels.csv',r/'QARC-NEXT-059/dedup.json']
    hist,need,dd=[json.loads(files[i].read_bytes()) for i in [0,1,3]]
    assert dd['unique']==373 and dd['counts']['pixel']==dict(history=20,natural=193,overlap=0)
    forms=[dict(method=g['group'],beta=b,constant=g['pos']+b*g['neg'],scale=4*g['N'],
                terms={i:[b*x,-x] for i,x in enumerate(g['coeff']) if x}) for g in hist['groups'] for b in [.25,.5,1,2,4]]
    idx={};terms=defaultdict(dict)
    with files[2].open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['axis']!='old601':continue
            i=idx.setdefault((row['key'],row['node']),len(idx)+30)
            v=int(row['withdraw_diff']);rule=row['rule'];assert i not in terms[rule]
            terms[rule][i]=[-v,v]
    for rule,t in terms.items():
        s=need['old601/'+rule]
        assert len(t)==s['unknown']
        forms.append(dict(method='A/'+rule,beta=1,constant=s['known'],scale=4*s['n'],terms=t))
    return forms,{str(p.relative_to(r).as_posix()):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files}

def sign(l,h):
    return 1 if l>0 else -1 if h<0 else 0 if l==h==0 else None

class Queue:
    def __init__(self,forms):
        self.forms=forms;self.by=defaultdict(dict);self.bounds=[];self.done={}
        for g,(c,t,d,method) in enumerate(forms):
            self.bounds.append([c+sum(map(min,t.values())),c+sum(map(max,t.values()))])
            for i,y in t.items():self.by[i][g]=y
        self.open={g for g,h in enumerate(self.bounds) if sign(*h) is None}
    def feed(self,i,v):
        if i not in self.by or i in self.done or type(v)!=int or v not in (0,1):raise ValueError('invalid or duplicate finalized task')
        self.done[i]=v
        for g,z in self.by[i].items():
            b=self.bounds[g];b[0]+=z[v]-min(z);b[1]+=z[v]-max(z)
            if sign(*b)!=None:self.open.discard(g)
    def order(self,tiebreak):
        # No knowledge of labels. Number of different comparison blocks first,
        # then number of cost rows. Use a blinded random tie breaker.
        def priority(i):
            gs=self.by[i].keys() & self.open
            return -len({self.forms[g][3] for g in gs}),-len(gs),tiebreak[i]
        return sorted((i for i in self.by if i not in self.done and self.open.intersection(self.by[i])),key=priority)
    def certificate(self):
        return [dict(lo=l,hi=h,denominator=self.forms[g][2],sign=sign(l,h)) for g,(l,h) in enumerate(self.bounds)]

def oracle(forms,Y):
    # Omniscient, ex post. Enumerate shared tasks per independent block; private
    # tasks have equal step size per row, so only the two favourable counts matter.
    incidence=defaultdict(set);methods=defaultdict(list)
    for c,t,d,g in forms:
        if not t:continue
        for i in t:incidence[i].add(g)
        methods[g].append((c,t))
    out=[];remaining=set(methods);branches=0
    while remaining:
        G={min(remaining)}
        while True:
            N=set.union(*(z for z in incidence.values() if z&G))
            if N==G:break
            G=N
        remaining-=G
        shared=sorted(i for i,z in incidence.items() if len(z)>1 and z&G)
        blocks=[]
        for g in sorted(G):
            c,t=methods[g][0];T=set(t)-set(shared)
            pos=[i for i in sorted(T) if t[i][Y[i]]==max(t[i])]
            neg=sorted(T-set(pos));req=[0,0];bonus=[]
            for c,x in methods[g]:
                assert set(x)==set(t)
                widths={abs(a-b) for a,b in x.values()};assert len(widths)==1
                w=widths.pop()
                good={i for i,v in x.items() if v[Y[i]]==max(v)}
                assert good&T==set(pos) and all((x[i][0]<x[i][1])==(t[i][0]<t[i][1]) for i in t)
                L=c+sum(map(min,x.values()));U=c+sum(map(max,x.values()))
                V=L+w*len(good)
                if V>=0:req[0]=max(req[0],(-L+int(V>0)+w-1)//w)
                if V<=0:req[1]=max(req[1],(U+int(V<0)+w-1)//w)
            blocks.append((req,pos,neg,set(shared)&good,set(shared)&(set(t)-good)))
        best=None
        for bits in range(1<<len(shared)):
            branches+=1
            chosen={i for j,i in enumerate(shared) if bits>>j&1}
            for req,pos,neg,h,l in blocks:
                np=max(0,req[0]-len(chosen&h));nn=max(0,req[1]-len(chosen&l))
                if np>len(pos) or nn>len(neg):break
                chosen.update(pos[:np]);chosen.update(neg[:nn])
            else:
                if best is None or len(chosen)<len(best):best=chosen
        assert best is not None
        out+=sorted(best)
    return out,branches

def admin(path,answers):
    # Files are read-only snapshots supplied by an authorized administrator.
    def unique(items):
        d=dict(items)
        if len(d)!=len(items):raise ValueError('duplicate key')
        return d
    load=lambda p:json.loads(Path(p).read_bytes(),object_pairs_hook=unique)
    def fingerprint(rows):
        rr=sorted(rows,key=lambda r:(r['method'],F(str(r['beta']))))
        if len({(r['method'],r['beta']) for r in rr})!=53:raise ValueError('nonunique comparison')
        norms=freeze(rr); tasks={i for c,t,d,g in norms for i in t}
        return ([(g,str(F(str(r['beta']))),c,d) for r,(c,t,d,g) in zip(rr,norms)],
                sorted(tuple(t.get(i,(0,0)) for c,t,d,g in norms) for i in tasks))
    raw=load(path)
    if fingerprint(raw)!=fingerprint(source()[0]):raise ValueError('comparison or signed incidence mismatch')
    forms=freeze(raw);q=Queue(forms)
    for i,pair in load(answers).items():
        if i not in q.by or not set(pair)<=set('ABC') or not set(pair.values())<={'0','1','?','D','X'}:raise ValueError('invalid vote')
        if 'C' in pair and (not {'A','B'}<=set(pair) or pair['A']==pair['B'] and pair['A'] in ('0','1')):raise ValueError('unexpected adjudication')
        if 'A' not in pair or 'B' not in pair:continue
        y=pair['A'] if pair['A']==pair['B'] and pair['A'] in ('0','1') else pair.get('C')
        if y in ('0','1'):q.feed(i,int(y))
    tie={i:hashlib.sha256(('077:'+i).encode()).hexdigest() for i in q.by}
    order=q.order(tie)
    return dict(stop_sign_only=not q.open,intervals=q.certificate(),priority=order,
                finalized=len(q.done),pending=len(q.by)-len(q.done),scope='ADMIN ONLY / no authorization to bypass completion')
def simulate():
    t=time.perf_counter();raw,hashes=source();forms=freeze(raw);q=Queue(forms)
    trials=[];coverage=Counter(len({forms[g][3] for g in v}) for v in q.by.values())
    random_rows=[]
    for seed in range(77000,77030):
        rng=random.Random(seed);base=list(range(373));rng.shuffle(base)
        tie={i:j for j,i in enumerate(base)};R=[rng.random() for _ in base]
        for rate in [20,50,80]:
            Y=[int(x*100<rate) for x in R]
            best,branches=oracle(forms,Y)
            rec={'seed':seed,'percent':rate,'oracle':len(best),'branches':branches}
            evidence={'seed':seed,'percent':rate,'simulated_only':True,'Y':''.join(map(str,Y)),'oracle':best}
            for key,order in [('random',base),('shared',q.order(tie))]:
                run=Queue(forms);asked=[];early=[]
                for i in order:
                    if run.open.intersection(run.by[i]):
                        run.feed(i,Y[i]);asked.append(i)
                        if len(asked) in [10,50,150]:early.append(53-len(run.open))
                assert not run.open and len(asked)>=len(best)
                rec[key]=len(asked)
                for step,v in zip([10,50,150],early):rec[f'{key}_{step}']=v
                evidence[key]=asked
            evidence['signs']=[x['sign'] for x in run.certificate()]
            random_rows.append(evidence);trials.append(rec)
    with (H/'cost.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,trials[0]);w.writeheader();w.writerows(trials)
    (H/'simulation.jsonl').write_text(''.join(json.dumps(a,separators=(',',':'))+'\n' for a in random_rows),encoding='utf8')
    hashes['schedule.py']=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    summary=dict(mode='SIMULATED LABELS / REAL DESIGN MATRIX',hashes=hashes,python=platform.python_version(),seconds=time.perf_counter()-t,
                 by_methods=dict(coverage),initial_resolved=53-len(q.open),initial_nonpivotal=373-len(q.order({i:i for i in q.by})),
                 averages={p:{k:mean(x[k] for x in trials if x['percent']==p) for k in trials[0] if k not in ('percent','seed')} for p in (20,50,80)})
    (H/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8');print(summary)

if __name__=='__main__':
    if len(sys.argv)==1:simulate()
    elif len(sys.argv)==4 and sys.argv[1]=='--admin':print(json.dumps(admin(*sys.argv[2:]),ensure_ascii=False))
    else:raise SystemExit('schedule.py [--admin forms.json finalized-seats.json]')
