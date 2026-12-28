"""Mathematical benchmarks only. One warmup, three timed replicates."""
from pathlib import Path
import sys,time,csv,random,statistics,psutil,itertools,gc,json
H=Path(__file__).resolve().parent;R=H.parent
for n in [46,51,70,71,72,73]:sys.path.insert(0,str(R/f'QARC-NEXT-{n:03d}'))
from flow import decide
from cutcheck_old import check
from sparse import decide as hyper
from sparsecheck import verify
from implicit import pair
from classify import solve
from capacity import formula
from compact import compact
from pricing import play,build
import networkx as nx
if not __debug__:raise RuntimeError
clock=time.perf_counter
proc=psutil.Process()
def measure(name,n,m,seed,rep,gen,run,checkfn):
 if psutil.virtual_memory().available<400*2**20:raise MemoryError
 a=clock();inputs=gen();b=clock();out=run(inputs);c=clock();status,support,steps,error=checkfn(inputs,out);end=clock()
 assert error<1e-7
 if rep>=0:
  writer.writerow([name,n,m,seed,rep,b-a,c-b,end-c,end-a,proc.memory_info().peak_wset,status,support,steps,error]);file.flush()
def product(n,rep):
 h=n//2;edges=[(2*i,2*i+1) for i in range(h)];m=1<<h
 def actions():return tuple(sum(1<<j for j in J) for J in itertools.product(*edges))
 def dual(G,x):
  A,B,v=x
  assert A|B==set(G) and not A&B and all(i in A or j in A for i,j in edges) and all(i in B or j in B for i,j in edges)
  return v,2,0,abs(v-h)
 def graph():
  G=nx.Graph();G.add_edges_from(edges);return G
 def oracle():
  # each independent directed constraint is weak, 0.15 score gap above 0.1 tolerance
  return build([0,15*(25<<40)//100]*h,list(range(n)),{e:1 for e in edges},0)[0]
 def cap(g):
  formula.cache_clear();return formula(g,h)
 def marg(a):
  compact.cache_clear();return compact(a,n)
 def run(name,gen,fn,ch):measure(name,n,m,0,rep,gen,fn,ch)
 run('pair',graph,pair,dual)
 if n<=32:run('capacity',lambda:((2,1),)*h,cap,lambda g,x:(str(x[-1]),'',0,abs(float(x[-1])-h)))
 run('pricing',oracle,lambda u:play(u,n),lambda g,x:(x['upper']*n,x['pool'],x['steps'],max(abs(x[q]*n-h) for q in ('lower','upper'))))
 if n<=16:
  run('distance',actions,lambda a:solve(list(a),n),lambda a,x:(x['hi'],sum(t!='0' for t in x['p']),x['iterations'],abs(float(x['hi'])-h)))
  run('compact',actions,marg,lambda a,x:(x[1],sum(t>0 for t in x[2]),'',abs(x[1]-h)))
 if n<=10:run('truth',actions,lambda a:max(sum((z^t).bit_count() for z in a)/m-min((z^t).bit_count() for z in a) for t in range(1<<n)),lambda a,x:(x,m,0,abs(x-h)))
def graph(n,seed,rep):
 rnd=random.Random(78000+seed);E=[(i,(i+1)%n) for i in range(n)];E+= [(i,j) for i in range(n) for j in range(i+2,n) if (i,j)!=(0,n-1) and rnd.random()<.18]
 for method in ['flow','sparse']+(['distance'] if n<=16 else []):
  def ch(a,x):
   if method=='flow':return ('q' in x,len(x.get('q',[])),'',int(not check(n,a,x)))
   if method=='sparse':return (x['kind']!='separate',len(x.get('pairs',[])),x['steps'],int(not verify(a,n,x)))
   return (x['status']=='optimal-uniform',sum(t!='0' for t in x['p']),x['iterations'],x['residual'])
  measure('graph-'+method,n,len(E),78000+seed,rep,lambda:list(E) if method=='flow' else [(1<<i)+(1<<j) for i,j in E],lambda a:decide(n,a) if method=='flow' else hyper(a,n) if method=='sparse' else solve(a,n),ch)
def scale(m,rep):
 def make():
  # each half-weight action paired with its complement
  a=[]
  for s in itertools.islice(itertools.combinations(range(1,128),63),m//2):
   t=1+sum(1<<i for i in s);a.extend([t,((1<<128)-1)^t])
  return a
 measure('regular',128,m,78100,rep,make,lambda a:hyper(a,128),lambda a,x:(x['kind'],m,0,int(not verify(a,128,x))))
if __name__=='__main__':
 with (H/'timings.csv').open('w',newline='') as file:
  writer=csv.writer(file);writer.writerow('method n m seed rep build_s solve_with_certificate_s check_s total_s process_peak_bytes answer support_or_pool steps error'.split())
  for n in [4,5,6,8,10,16,32,64,128]:
   for rep in range(-1,3):
    if n%2==0:product(n,rep)
    for seed in range(10):graph(n,seed,rep)
   print('n',n,flush=True)
  for m in [10,100,1000,10000,100000]:
   for rep in range(-1,3):scale(m,rep)
   print('m',m,flush=True)
 with (H/'timings.csv').open() as f:rows=list(csv.DictReader(f))
 agg={}
 for x in rows:
  if x['method'].startswith('graph-'):agg.setdefault((x['n'],x['seed']),set()).add(x['answer'])
 assert all(len(v)==1 for v in agg.values())
 print('PASS',len(rows),max(float(x['error']) for x in rows))

