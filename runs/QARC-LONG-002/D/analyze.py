from pathlib import Path
import csv,json,gzip,hashlib,zipfile,sys
import numpy as np
from collections import defaultdict
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
H=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_bytes())
def table(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (H/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def write(n,fig):
    for fmt in ['svg','png','pdf']:
        fig.savefig(H/(n+'.'+fmt),dpi=180,metadata={'svg':{'Date':None},'pdf':{'CreationDate':None},'png':{}}[fmt],bbox_inches='tight')
    plt.close(fig)
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'QARC-D','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
pa=['#006c68','#b94820','#153955']
res=[];g={};flags={}
with zipfile.ZipFile(H/'grid.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for c in load(H/'grid-plan.json')['cells']:
        ds,a,e,tau,seed,w=c
        key='-'.join(map(str,c));name=key+'.json';p=H/'grid'/name
        if not p.exists():raise ValueError(name)
        r=load(p);b=bytes.fromhex(r.pop('bits'));assert hashlib.sha256(b).hexdigest()==r['result_sha']
        assert r['code']==hashlib.sha256((H/'sweep.py').read_bytes()).hexdigest()
        for field,m in [('N',1),('D',2),('K',4)]:assert sum(bool(x&m) for x in b)==r[field]
        flags[tuple(c)]=np.frombuffer(b,dtype='uint8');g[tuple(c)]=r
        r.update(dict(eps=e,tau=tau,level=w,KN=r['K']/r['N'] if r['N'] else None,KD=r['K']/r['D'] if r['D'] else None))
        res.append(r)
        zi=zipfile.ZipInfo(name);zi.compress_type=zipfile.ZIP_DEFLATED;z.writestr(zi,p.read_bytes())
save('grid.csv',res)
print('grid',len(res),sum(x['sample_count'] for x in res),'verified',sum(x['verified'] for x in res),'seconds',sum(x['runtime'] for x in res))
agg=[]
for c,r in g.items():
    ds,a,e,u,seed,w=c
    if seed!=42:continue
    v=np.array([g[ds,a,e,u,b,w]['KN'] for b in load(H/'PLAN.json')['seeds']])
    d=v-g[ds,'budget',10,20,0,4]['KN']
    h=t.ppf(.975,9)*v.std(ddof=1)/np.sqrt(10)
    agg.append(dict(dataset=ds,method=a,level=w,N=10,mean=v.mean(),sd=v.std(ddof=1),median=np.median(v),min=v.min(),max=v.max(),lo=v.mean()-h,hi=v.mean()+h,mean_delta=d.mean(),below=sum(d<0),above=sum(d>0),equal=sum(d==0)))
save('stress.csv',agg)
for ds in ['common','coco']:
    print(ds,[(a,g[ds,a,10,20,0,4]['D'],g[ds,a,10,20,0,4]['K']) for a in ['budget','direct','wrongbox','both','first','last','flat','round2','scale50','scale150','temperature05','temperature2']])
    print('budget',[(r['tau'],r['D'],r['K']) for r in res if r['dataset']==ds and r['eps']==10 and r['method']=='budget'])
    print('K at 50%',[(r['method'],round(100*r['mean'],3)) for r in agg if r['dataset']==ds and r['level']==50])
fig,ax=plt.subplots(2,2,figsize=(11,6.4),layout='constrained')
for i,ds in enumerate(['common','coco']):
    eps=[0,5,10,20];tau=[0,1,2,5,10,15,20,30,40,50,75,100]
    a=ax[i,0];m=np.array([[100*g[ds,'budget',e,u,0,4]['KN'] for u in tau] for e in eps])
    a.imshow(m,cmap='GnBu',aspect='auto',vmin=0,vmax=max(m.max(),1))
    for (y,x),v in np.ndenumerate(m):a.text(x,y,f'{v:.1f}',ha='center',va='center',size=8,color='white' if v>m.max()*.60 else '#102b44')
    a.set(xticks=range(len(tau)),xticklabels=tau,yticks=range(4),yticklabels=eps,xlabel='后台半径 τ（%）',ylabel='边容差 ε（%）',title=['A   Open Images','C   COCO-Stuff'][i]+'    全队列 K/N（%）')
    a=ax[i,1]
    for j,name in enumerate(['gauss','uniform','combined']):
        q=[r for r in agg if r['dataset']==ds and r['method']==name]
        a.plot([r['level'] for r in q],[100*r['mean'] for r in q],color=pa[j],marker='os^'[j],label=['高斯','均匀','高斯、删边与重选'][j],lw=1.6,ms=4)
    a.axhline(100*g[ds,'budget',10,20,0,4]['KN'],ls=':',lw=1,color='gray')
    a.set(xlabel='分数扰动幅度（%）',ylabel='全队列 K/N（%）',title=['B   Open Images','D   COCO-Stuff'][i]+'    十种子均值')
    a.legend(frameon=False,fontsize=8);a.grid(alpha=.18)
write('stress',fig)
scale=table(H/'scale.csv');assert len(scale)==108
fig,ax=plt.subplots(1,2,figsize=(10.6,3.25),layout='constrained')
ns=sorted({int(r['n']) for r in scale})
for m,col,style,lab in zip(['warm_p2','warm_enum','reverse'],pa,'os^',['两端筛查','逐项尝试','反向独立验算']):
    ax[0].loglog(ns,[np.median([1000*float(r[m]) for r in scale if int(r['n'])==n]) for n in ns],color=col,marker=style,label=lab,ms=4)
ax[0].set(xlabel='节点数',ylabel='中位毫秒（对数轴）',title='A   每图单束的执行时间');ax[0].legend(frameon=False,fontsize=8)
mem=[max(float(r['peak_MiB']) for r in scale if int(r['n'])==n) for n in ns]
ax[1].semilogx(ns,mem,color=pa[0],marker='o',ms=4);ax[1].set(xlabel='节点数',ylabel='进程累计峰值（MiB）',title='B   同一进程顺序扩图')
for a in ax:a.grid(alpha=.2)
write('speed',fig)
print('100k',mem[-1],[(m,np.median([float(r[m])*1000 for r in scale if int(r['n'])==100000])) for m in ['p2','enumerate','warm_p2','warm_enum','reverse']])
pix=[];mats=defaultdict(list);time=0;peak=0
for seed in load(H/'PLAN.json')['seeds']:
    j=load(H/'pixel'/f'{seed}.json');p=H/'pixel'/j['output_path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==j['sha256']
    time+=j['runtime'];peak=max(peak,j['peak_gpu_bytes'])
    with gzip.open(p,'rb') as f:data=list(map(json.loads,f))
    for r in j['summary']:
        arm=r['arm'];v=[x for x in data if x[1]==arm]
        assert len(set(x[0] for x in v))==3998
        d,k,y,z=np.array([x[3:] for x in sorted(v)],int).T
        assert sum(y)==r['D'] and sum(z)==r['K'] and sum(d*y)==r['common']
        assert ((z-k)*d*y).sum()==r['gain']-r['loss']
        mats[arm].append(np.array([(z-k)*d*y,d*y]));pix.append(dict(seed=seed,**r,paired_delta=(r['gain']-r['loss'])/r['common']))
save('pixel.csv',pix)
print('GPU',time,peak)
for arm,arr in mats.items():
    x,y=np.mean(arr,axis=0);rng=np.random.default_rng(20261227);a=[]
    for j in range(40):
        ix=rng.integers(0,len(x),(50,len(x)));a.extend(x[ix].sum(1)/y[ix].sum(1))
    print(arm,'ratio pooled',100*x.sum()/y.sum(),'bootstrap',100*np.quantile(a,[.025,.975]),'mean of ratios',100*np.mean([r['paired_delta'] for r in pix if r['arm']==arm]),'range',np.array([min(r['paired_delta'] for r in pix if r['arm']==arm),max(r['paired_delta'] for r in pix if r['arm']==arm)])*100)
