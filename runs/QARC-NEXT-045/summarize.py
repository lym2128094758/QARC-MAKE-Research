from pathlib import Path
import sys,math,functools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import *
def summarize(home):
 graphs=load(home/'graphs.json');details=[];groups=collections.defaultdict(list)
 for z in read(home/'decisions.gz'):
  opt=z['opt'];M=functools.reduce(int.__and__,opt);P=functools.reduce(int.__or__,opt)
  y=z['y'];u=bits(M^P);a=z['act'];yset=[w for w in range(16) if all(l==-1 or (w>>j&1)==l for j,l in enumerate(y))]
  risks=[[((15^m)^w).bit_count() for m in opt] for w in yset]
  gap=[r[opt.index(a['exact'])]-min(r) for r in risks]
  spans=[max(r)-min(r) for r in risks]
  pairs=[(i,j) for i in range(len(opt)) for j in range(i)]
  signs=[{(v[i]>v[j])-(v[i]<v[j]) for v in risks} for i,j in pairs]
  x=dict(key=z['key'],cohort=z['group'],axis=z['axis'],model=z['model'],budget=z['b'],k=4,r=z['r'],count=len(opt),M=M,P=P,K=15^P,U=P^M,intersection=M.bit_count(),union=P.bit_count(),keep=4-P.bit_count(),flex=len(u),certain_conflict=int(any(0 not in v for v in signs)),ambiguous=int(any(len(v)>1 for v in signs)),same=int(len({a[k] for k in ['exact','gap','score','regret']})==1),gain_lo=min(gap)/4,gain_hi=max(gap)/4,span_lo=min(spans)/4,span_hi=max(spans)/4,known=sum(v>=0 for v in y),depth=z['depth'],multiparent=z['multi'],calibration={'common':'5fold','old601':'936fit' if z['group']=='transfer043' or z['group'] in ('pilot','A','B') else '1000fit','coco':'COCO-fit'}[z['axis']])
  details.append(x)
  for k in ['all','axis','model','depth','known','multiparent','calibration','r','joint']:
   val='all' if k=='all' else '/'.join([x['axis'],x['model']]) if k=='joint' else x[k]
   groups[x['cohort'],x['budget'],k,val].append(x)
 rows=[]
 for (group,b,k,val),rr in groups.items():
  cnt=collections.Counter(x['count'] for x in rr);n=len(rr)
  rows.append(dict(group=group,b=b,stratum=k,value=val,k=4,n=n,images=len(set(x['key'] for x in rr)),infeasible=0,unique=cnt[1],multiple=n-cnt[1],multi_rate=1-cnt[1]/n,maxsets=max(cnt),hist=json.dumps(cnt),**{'avg_'+j:sum(x[j] for x in rr)/n for j in ['count','intersection','union','keep','flex','certain_conflict','ambiguous','same','gain_lo','gain_hi','span_lo','span_hi']},certain_gain=sum(x['gain_lo']>0 for x in rr),possible_gain=sum(x['gain_hi']>0 for x in rr)))
 write(home/'statistics.csv',rows);write(home/'membership.csv',details)
 print([(r['group'],r['b'],r['hist'],r['certain_gain'],r['possible_gain']) for r in rows if r['stratum']=='all'])
if __name__=='__main__':summarize(H)
