"""QARC-P2. At most two releases suffice to test the first blocker. No transitive closure."""
import time,os,sys,csv,ctypes,json,random,platform,subprocess,datetime,hashlib,math
from pathlib import Path
from collections import deque
H=Path(__file__).resolve().parent
def validate(s,q,edges,t,e):
    n=len(s)
    if n<1 or not q or len(set(q))!=len(q) or any(not 0<=u<n for u in q):raise ValueError('invalid query')
    if min(t,e)<0 or any(not 0<=x<=100 for x in s):raise ValueError('invalid box')
    if any(not 0<=a<b<n for a,b in edges):raise ValueError('supply a topologically indexed DAG')
def decide(s,q,E,t,e,fast=True):
    n=len(s);Q=set(q)
    def test(release,single=False):
        lower=[max(0,x-t) for x in s];upper=[min(100,x+t) for x in s]
        if not single:
            for i in Q:lower[i]=upper[i]=s[i]
        if release is not None:lower[release]=0;upper[release]=100
        source=list(range(n))
        for a,b in E:
            if upper[b]>upper[a]+e:upper[b]=upper[a]+e;source[b]=source[a]
        for b in range(n):
            if lower[b]>upper[b]:return source[b],b
        return None
    if len(q)<3:
        if any(test(i,True) for i in q):return False,False
    elif test(None,True):return False,False
    first=test(None)
    if not first:return True,False
    return True,all(test(i) is not None for i in (sorted(Q.intersection(first)) if fast else q))
def reverse(s,q,E,t,e):
    def ok(i,single):
        a=[max(0,x-t) for x in s];b=[min(100,x+t) for x in s]
        if not single:
            for j in q:a[j]=b[j]=s[j]
        a[i]=0;b[i]=100
        for u,v in reversed(E):a[u]=max(a[u],a[v]-e)
        return all(x<=y for x,y in zip(a,b))
    d=all(ok(i,True) for i in q)
    return d,d and not any(ok(i,False) for i in q)
def high():
    if os.name!='nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    class PM(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('fault',ctypes.c_ulong)]+[(v,ctypes.c_size_t) for v in 'abcdefgh']
    p=PM();p.size=ctypes.sizeof(p)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),p.size)
    return p.a/2**20
def boundary():
    for s,q,E in [([],[],[]),([20],[],[]),([20],[0,0],[]),([float('nan')],[0],[]),([101],[0],[]),([1,2],[0],[(1,0),(0,1)]),([1],[1],[])]:
        try:validate(s,q,E,0,0)
        except ValueError:continue
        raise AssertionError(s)
    import itertools
    cases=0
    for n,E in [(1,[]),(4,[]),(4,[(0,1),(0,2),(1,3),(2,3)]),(4,[(0,1),(2,3)]),(4,[(0,1),(1,2),(2,3)])]:
        for s in itertools.product([0,50,100],repeat=n):
            for k in range(1,n+1):
                for q in itertools.combinations(range(n),k):
                    for t in (0,25,50,100):
                        validate(s,q,E,t,0)
                        assert decide(s,q,E,t,0)==reverse(s,q,E,t,0)
                        cases+=1
    print('boundary invalid rejected 7, exact crosschecks',cases,flush=True)
def run():
    boundary()
    git=subprocess.check_output(['git','log','-1','--format=%H','--','speed.py'],cwd=H,text=True).strip()
    perf=time.perf_counter
    with (H/'scale.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('git_commit n family h k seed iteration setup graph query validate p2 enumerate reverse peak_MiB D K throughput_s warm_p2 warm_enum start_utc end_utc input_sha'.split())
        for n in (10,50,100,500,1000,5000,10000,50000,100000):
            for family,k in [('chain',4),('star',min(n,8)),('diamond',min(n,16)),('sparse',4)]:
                for trial in range(3):
                    now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
                    utc=now();start=perf()
                    seed=[42,123,3407][trial];rng=random.Random(seed)
                    s=[rng.randrange(101) for _ in range(n)];a=perf()
                    if family=='chain':E=[(j-1,j) for j in range(1,n)]
                    elif family=='star':E=[(0,j) for j in range(1,n)]
                    elif family=='diamond':E=[(u,v) for v in range(1,n) for u in sorted({(v-1)//2,max(0,(v-3)//2)})]
                    else:E=[(rng.randrange(j),j) for j in range(1,n) if rng.random()<.5]
                    b=perf();q=rng.sample(range(n),k);c=perf()
                    t=50 if trial!=1 else 20
                    validate(s,q,E,t,10);d=perf();r=decide(s,q,E,t,10);g=perf()
                    r2=decide(s,q,E,t,10,False);h=perf();r3=reverse(s,q,E,t,10);j=perf()
                    assert r==r2==r3
                    t0=perf();assert decide(s,q,E,t,10,False)==r;t1=perf();assert decide(s,q,E,t,10)==r;t2=perf()
                    w.writerow([git,n,family,len(E),k,seed,trial,a-start,b-a,c-b,d-c,g-d,h-g,j-h,high(),*map(int,r),1/(g-d),t2-t1,t1-t0,utc,now(),hashlib.sha256(json.dumps([s,q,E,t]).encode()).hexdigest()])
                    f.flush()
            print('scale',n,'peak process MiB',high(),flush=True)
if __name__=='__main__':run()
