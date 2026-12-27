"""Independent pricing certificate audit. Rebuild all optimal actions by projection, never trust the restricted pool."""
from pathlib import Path
import sys,json,gzip,csv,math,collections,time
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W));from complete import family,project,load,read,paths,T,E,R,np
def main():
 records=list(read(W/'pricing.gz'));assert len(records)==520
 t=time.time();seen=set();nc=0
 for tag in ('045','050'):
  src=R/('QARC-NEXT-'+tag);rows=list(read(src/'contracts.gz'));g=load(src/'graphs.json');ps={k:paths(*v)[0] for k,v in g.items()}
  for r in records:
   if r['tag']!=tag:continue
   i=r['index'];k=r['k'];b=r['b'];key=(tag,i,k,b);assert key not in seen;seen.add(key)
   z=rows[i];s=np.array(z['s']);ax=g[z['axis']][0];a,c,h=ps[z['axis']];gap=s[c]-s[a]-E*h
   query=np.lexsort((np.argsort(np.argsort(ax)),-s)).tolist()[:k];idx={u:j for j,u in enumerate(query)}
   gaps=[(idx.get(int(a[l]),-int(a[l])-1),idx.get(int(c[l]),-int(c[l])-1),int(gap[l])) for l in np.flatnonzero(gap>0)]
   opt,upper=family(project(range(k),gaps,T,b));assert upper==len(opt)==r['total'] and set(r['masks'])<=set(opt)
   nc+=upper
   for col,x,op in [('primal','upper',max),('dual','lower',min)]:
    p=r[col];assert min(p)>=-1e-7 and len(p)==len(r['masks']) and abs(sum(p)-1)<1e-7
    val=op(sum(w*(m^z).bit_count() for w,z in zip(p,r['masks'])) for m in opt)/k
    assert abs(val-r[x])<1e-7
   assert -1e-7<=r['upper']-r['lower']<1e-7
 print('PASS',len(seen),'candidate actions',nc,'seconds',time.time()-t)
if __name__=='__main__':main()
