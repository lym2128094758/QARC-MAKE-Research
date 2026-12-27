"""Input trace only. Cells never pooled for effects. No dependence on fitted models or the policy generator."""
import collections,itertools,json,gzip,csv,sys,io,math,hashlib,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
S=25*2**40;D=('exact','lowest','violation');M=D+('random50','uniform24')
def ratio(x,y):return x/y if y else 'NA'
def put(file,rows):
 t=io.StringIO(newline='');w=csv.DictWriter(t,rows[0].keys(),lineterminator='\n')
 w.writeheader();w.writerows(rows)
 if '--check' in sys.argv:
  assert (H/file).read_text(encoding='utf8')==t.getvalue(),file
 else:(H/file).write_bytes(t.getvalue().encode())
def flag(p,n,u):
 if not p+n+u:return 'EMPTY'
 if not p+n:return 'NO_TRUTH'
 if not n:return 'ONLY_POS'
 if not p:return 'ONLY_NEG'
 return 'PARTIAL' if u else 'BOTH_COMPLETE'
def rkeep(r,k):
 m=15
 for a in r['withdrawals'][k]:m &= 15^a
 return m
def common(r,ks):
 c=15
 for k in ks:c &= rkeep(r,k)
 return c
def traits(r,mask):
 return [sum(((mask>>i)&1)*(v==j) for i,v in enumerate(r['y'])) for j in [1,0,-1]]
def average_precision(x):
 # Keyed by integer score. Equal scores enter together. Exposure weights, not duplicated independent labels.
 p=sum(v[1] for v in x.values());n=sum(v[0] for v in x.values())
 if not n*p:return None
 seen=good=0;ap=0
 for s in sorted(x,reverse=True):
  neg,pos=x[s];seen+=neg+pos;good+=pos
  ap+=pos*good/seen
 return ap/p
def quality(rows):
 p=n=u=tp=fp=0;by=collections.defaultdict(lambda:collections.defaultdict(lambda:[0.,0.]))
 imgs=set();allimgs=set()
 for unit,name,y,s,w in rows:
  assert s is not None
  allimgs.add(unit)
  if y==-1:u+=w;continue
  imgs.add(unit);p+=w*y;n+=w*(1-y);by[name][s][y]+=w
  tp+=w*y*(s>=S//2);fp+=w*(1-y)*(s>=S//2)
 aps=[q for z in by.values() if (q:=average_precision(z)) is not None]
 return dict(n_support_images=len(allimgs),n_known_images=len(imgs),support=p+n+u,pos=p,neg=n,unknown=u,status=flag(p,n,u),known_f1=2*tp/(p+tp+fp) if p*n else 'NA',known_f1_n=p+n if p*n else 0,ap_classes=len(aps),known_map=sum(aps)/len(aps) if aps else 'NA',ap_positions=sum(sum(sum(v) for v in z.values()) for z in by.values() if average_precision(z) is not None),complete_f1=2*tp/(p+tp+fp) if p*n and not u else 'NA',complete_map=sum(aps)/len(aps) if aps and not u else 'NA')
def samples(r,k,mask):
 for a,n in collections.Counter(r['withdrawals'][k]).items():
  for i,s in enumerate(r['display'][str(a)]):
   if mask>>i&1 and s is not None:yield r['key'],r['names'][i],r['y'][i],s,n/len(r['withdrawals'][k])
def pooled(g,k,mask):
 return quality(itertools.chain.from_iterable(samples(r,k,mask(r)) for r in g))
def one_draw(g,ks,who):
 for r in g:
  support=common(r,ks)
  for a,n in collections.Counter(r['withdrawals']['uniform24']).items():
   mask=support & ~a
   choice=a if who=='uniform24' else r['withdrawals'][who][0]
   for i,v in enumerate(r['display'][str(choice)]):
    if mask>>i&1:yield r['key'],r['names'][i],r['y'][i],v,n/24
def risk(r,k):
 draws=r['withdrawals'][k];ys=np.array(r['y']);known=ys>=0
 keep=np.mean([[(1-(a>>i&1)) for i in range(4)] for a in draws],axis=0)
 positive=np.mean([[int(v is not None and v>=S//2) for v in r['display'][str(a)]] for a in draws],axis=0)
 lo=np.where(known,np.where(ys>0,1-keep,keep),np.minimum(keep,1-keep))
 hi=np.where(known,lo,np.maximum(keep,1-keep))
 return keep,positive,np.array([1-keep.mean(),np.mean([a==15 for a in draws]),lo.mean(),hi.mean(),lo[known].sum(),np.sum((ys==1)*keep),np.sum((ys==0)*keep),np.sum((ys==1)*positive),np.sum((ys==0)*positive),positive.sum()])
def paired(y,d):
 # Difference of losses with the same (unseen) truth on both actions.
 return np.sum(np.where(y<0,-abs(d),d*(1-2*y)),axis=-1)/4,np.sum(np.where(y<0,abs(d),d*(1-2*y)),axis=-1)/4
def compare(g,by,ys):
 for k in M[1:]:
  diff=by[k]-by['exact'];l,h=paired(ys,diff)
  yield dict(comparison=k,changed=int((abs(diff)>1e-12).any(1).sum()),known_direction_win=int((h< -1e-12).sum()),known_direction_lose=int((l>1e-12).sum()),lo=l.mean(),hi=h.mean())
def matched(g):
 # Exact, lowest, violation and all permutations. Compare on the same image and same R count only.
 for k in ('lowest','violation','uniform24'):
  sums=collections.defaultdict(list)
  for r in g:
   a=r['withdrawals']['exact'][0];x=np.array([int(not (a>>i&1)) for i in range(4)])
   m=[b for b in r['withdrawals'][k] if b.bit_count()==a.bit_count()]
   if not m:continue
   z=np.mean([[(1-(b>>i&1)) for i in range(4)] for b in m],0)
   y=np.array(r['y'])
   l,h=paired(y,z-x)
   sums[a.bit_count()].append((len(m)/len(r['withdrawals'][k]),l,h,np.count_nonzero(y>=0),int(not np.array_equal(x,z))))
  for amount in range(1,5):
   r=sums[amount];a=np.asarray(r)
   yield dict(challenger=k,removed=amount,coverage=(4-amount)/4,total_eligible_exact=sum(z['withdrawals']['exact'][0].bit_count()==amount for z in g),matched=len(r),mean_match_probability_on_matched=a[:,0].mean() if r else 'NA',difference_lo=a[:,1].mean() if r else 'NA',difference_hi=a[:,2].mean() if r else 'NA',known=int(a[:,3].sum()) if r else 0,changed=int(a[:,4].sum()) if r else 0)
def main():
 start=time.time();cells=collections.defaultdict(list)
 for z in map(json.loads,gzip.open(H/'trace.jsonl.gz')):cells[z['cell']].append(z)
 support=[];detailed=[];action=[];compare_rows=[];fg=[];historical=[];mask_detail=[];stability=[]
 for cell,g in sorted(cells.items()):
  n=len(g);assert len({r['key'] for r in g})==n
  ys=np.array([r['y'] for r in g]);p=int((ys==1).sum());q=int((ys==0).sum())
  intro=dict(cell=cell,n=n)
  for r in g:
   a=common(r,D);m=common(r,D+('random50',));all24=common(r,D+('uniform24',))
   assert not all24
   z=traits(r,a);v=traits(r,m)
   cnt=[sum(not (draw>>i&1) for draw in r['withdrawals']['random50']) for i in range(4)]
   w=[sum(not (draw>>i&1) for draw in r['withdrawals']['uniform24']) for i in range(4)]
   assert max(w)<=18
   mask_detail.append(dict(cell=cell,key=r['key'],origin=r['origin'],common53=m,det=a,enum24=all24,status53=flag(*v),status_det=flag(*z),p_det=z[0],n_det=z[1],u_det=z[2],survival50='|'.join(map(str,cnt)),survival24='|'.join(map(str,w))))
  for label,ks in [('original',D+('random50',)),('A',D),*[(f'B_{i}_{j}',(i,j)) for i,j in itertools.combinations(D,2)],('E_all24',D+('uniform24',))]:
   choices=[common(r,ks) for r in g]
   zz=[traits(r,m) for r,m in zip(g,choices)]
   totals=np.sum(zz,axis=0).tolist();positions=sum(totals);hist=collections.Counter(flag(*row) for row in zz)
   support.append(dict(**intro,scheme=label,positions=positions,p=totals[0],neg=totals[1],u=totals[2],known_cases=sum(a+b>0 for a,b,c in zz),fully_labelled_nonempty=sum(a+b>0 and not c for a,b,c in zz),partially_labelled=sum(a+b>0 and c>0 for a,b,c in zz),**{k:hist[k] for k in ['EMPTY','NO_TRUTH','ONLY_POS','ONLY_NEG','PARTIAL','BOTH_COMPLETE']}))
   for k in ks:
    detailed.append(dict(**intro,scheme=label,method=k,**pooled(g,k,lambda r:common(r,ks))))
  for ks in [D,*[(k,) for k in D]]:
   for k in ks+('uniform24',):
    detailed.append(dict(**intro,scheme='D_'+'_'.join(ks),method=k,**quality(one_draw(g,ks,k))))
  by={};rng=np.random.default_rng(60001)
  weights=np.array([np.bincount(rng.integers(0,n,n),minlength=n) for j in range(2000)],float)/n
  for k in M:
   keep,pos,z=map(np.stack,zip(*(risk(r,k) for r in g)));by[k]=keep
   tot=z.sum(0);qual=pooled(g,k,lambda r:15)
   f1=2*tot[7]/(p+tot[7]+tot[8]) if p*q else 'NA'
   assert f1=='NA' or 0<=f1<=1
   measured=quality((r['key'],r['names'][i],r['y'][i],S if score else 0,nc/len(r['withdrawals'][k])) for r in g for b,nc in collections.Counter(r['withdrawals'][k]).items() for i,score in enumerate([1-(b>>j&1) for j in range(4)]))
   cut=np.quantile(weights@z[:,:4],[.025,.975],axis=0)
   row=dict(**intro,method=k,withdraw=tot[0]*4/n,coverage=1-tot[0]/n,empty=tot[1]/n,positive_n=p,negative_n=q,unknown_n=n*4-p-q,keep_positive=ratio(tot[5],p),keep_negative=ratio(tot[6],q),known_loss=ratio(tot[4],p+q),lo=tot[2]/n,hi=tot[3]/n,action_f1=measured['known_f1'],action_known_n=p+q,threshold_positive_recall=ratio(tot[7],p),threshold_negative_fire=ratio(tot[8],q),threshold_coverage=tot[9]/(4*n),bootstrap_withdraw_low=4*cut[0,0],bootstrap_withdraw_high=4*cut[1,0],bootstrap_outer_low=cut[0,2],bootstrap_outer_high=cut[1,3],**qual)
   action.append(row)
   detailed.append(dict(**intro,scheme='J_visible',method=k,**qual))
  for z in compare(g,by,ys):compare_rows.append(dict(**intro,**z))
  for z in matched(g):fg.append(dict(**intro,**z))
  for i in range(1,51):
   count=sum((common(r,D)&~r['withdrawals']['random50'][i-1]).bit_count() for r in g)
   prefix=sum((common(r,D)&~int(np.bitwise_or.reduce(r['withdrawals']['random50'][:i]))).bit_count() for r in g)
   stability.append(dict(**intro,draw=i,alone_support=count,prefix_support=prefix))
 for name,rows in [('masks',mask_detail),('support',support),('quality',detailed),('action',action),('paired',compare_rows),('matched',fg),('stability',stability)]:put(name+'.csv',rows)
 for scheme in ('original','A','E_all24'):
  for n in ('historic','transfer043','50/','51/'):
   sel=[r for r in support if r['scheme']==scheme and n in r['cell']]
   print(scheme,n,[sum(r[k] for r in sel) for k in ['n','positions','p','neg','u','known_cases']])
 print('rows',len(action),'cells',len(cells),'quality',len(detailed),'seconds',time.time()-start)
if __name__=='__main__':main()
