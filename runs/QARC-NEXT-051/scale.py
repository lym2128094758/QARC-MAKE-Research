"""Why calibration changes D. Exact K edge diagnostics, no test data and no optimization of thresholds."""
import sys,os,collections
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.special import expit
from scipy.stats import binomtest
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'));B=A/'QARC-044-055'
def main(m):
 rows=list(read(W/(m+'-flow.gz')));report=[];diagnostic=[];spec=load(W/(m+'-audit.json'));graphs=load(H/'graphs.json')
 for ds,params in spec.items():
  axis='common' if m=='oidv2' else 'old601' if ds=='oi' else 'coco'
  ax,e=graphs[axis];(a,c,h),_,_=paths(ax,e);p=B/ds/m/'matrix.npz';assert sha(p)==params['sha']
  f=np.load(p);x=f['raw'].astype(float);ids=f['ids'].tolist()
  for cal in ('native','z'):
   rr=[z for z in rows if z[0]==ds and z[2]==cal and z[3]=='own']
   assert len(rr)==len(ids)
   s=np.rint(expit(x*params['scale']+params['bias'] if cal=='native' else (x-params['mu'])/params['sd'])*2**40).astype('int64')*25
   dct=collections.Counter();witness=[]
   for j in range(0,len(s),512):
    batch=s[j:j+512];g=batch[:,c]-batch[:,a]-E*h;arg=g.argmax(1)
    for i,v in enumerate(arg):
     iid=ids[i+j];key=hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
     assert key==rr[j+i][1] and bool(g[i,v]<=2*T)==rr[j+i][4]
     if g[i,v]>2*T:dct[(int(a[v]),int(c[v]))]+=1
     witness.append([key,int(a[v]),int(c[v]),int(h[v]),int(g[i,v]),int((g[i]>2*T).sum())])
   diagnostic.append(dict(ds=ds,cal=cal,N=len(s),D=len(s)-sum(dct.values()),distinct_failure_witnesses=len(dct),max_witness_n=max(dct.values(),default=0),top=[[ax[u],ax[v],w] for (u,v),w in dct.most_common(8)],quantiles=np.quantile([v[4]/S for v in witness],[0,.25,.5,.75,.95,1]).tolist()))
   gz(W/f'{m}-{ds}-{cal}-witness.gz',witness)
  for family in ('own','fixed'):
   tab=[[v for v in rows if v[0]==ds and v[2]==k and v[3]==family] for k in ('native','z')]
   assert [x[1] for x in tab[0]]==[x[1] for x in tab[1]]
   dv=collections.Counter((x[4],y[4]) for x,y in zip(*tab));events=collections.Counter((x[5],y[5]) for x,y in zip(*tab) if x[4] and y[4])
   n,z=events[1,0],events[0,1]
   report.append(dict(ds=ds,family=family,N=len(ids),bothD=dv[1,1],onlyNativeD=dv[1,0],onlyZD=dv[0,1],neither=dv[0,0],nativeOnlyK_on_both=n,zOnlyK_on_both=z,sharedK=events[1,1],sign_p=binomtest(n,n+z).pvalue if n+z else None))
 write(W/(m+'-transitions.csv'),report);dump(W/(m+'-witness.json'),diagnostic)
 print(report)
if __name__=='__main__':main(sys.argv[1])
