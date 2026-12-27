"""Generate the observed multi-parent example and fixed-forest retention panel."""
from pathlib import Path
import gzip,json,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
H=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'pwn019'})
doc=json.loads((H/'audit.json').read_bytes());g=json.loads((H/'graph.json').read_bytes())
with gzip.open(H/'paths.jsonl.gz','rb') as f:
    c,key,bad,needed,_=next(r for r in map(json.loads,f) if r[0]==0 and r[3])
assert [45,46] in needed and all(t in g['edges'] for t in [[42,45],[45,46],[208,46],[10,326]])
assert doc['shared']['choices']['46']==45 and doc['shared']['upper']==0
ink='#153554';teal='#006b65';rust='#b34317';gray='#52687a'
fig=plt.figure(figsize=(12.4,4.8));ax=fig.add_axes([0,0,1,1],xlim=(0,124),ylim=(0,48));ax.axis('off')
def text(x,y,t,size=12,c=ink,b=False,ha='center'):
    ax.text(x,y,t,fontsize=size,ha=ha,va='center',weight='bold' if b else 'normal',color=c)
def box(x,y,label,width=17):
    ax.add_patch(FancyBboxPatch((x-width/2,y-2.15),width,4.3,boxstyle='round,pad=.05,rounding_size=.45',lw=1,edgecolor='#90b2c1',facecolor='#f2f7f9'))
    text(x,y,label,12.2,ink,True)
def arrow(a,b,c,dash=False):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',color=c,mutation_scale=16,lw=2,linestyle='--' if dash else '-'))
text(2,45,'A   同一条释义中的两组冲突端点',15,ink,True,'left')
text(2,40.5,'词义记录  '+key+'   ·   质心标准化，τ = 0.20',11,gray,False,'left')
box(11,34.5,'42  活动');box(11,24.2,'45  消遣');box(31.5,24.2,'208  表演艺术',19);box(21,11.4,'46  舞蹈')
box(50.5,24.2,'10  人',14);box(50.5,11.4,'326  女性',14)
arrow((11,32.2),(11,26.5),teal);arrow((11,22),(20.7,13.6),rust);arrow((31.5,22),(21.3,13.6),gray,True);arrow((50.5,22),(50.5,13.6),teal)
text(8.3,16.2,'必要入边',11.3,rust,True);text(34,16.2,'另一个父类',11,gray)
text(2,4,'须分别编辑 46 和 326。共享解为舞蹈保留父类 45。',11.4,gray,False,'left')
ax.plot([60,60],[2,46],color='#d8e3ea')
text(63,45,'B   原图告警与单父森林保留数',15,ink,True,'left')
text(63,40.5,'每档 1,000 条相同释义，横线长度为告警记录数',11,gray,False,'left')
for j,k in enumerate((1,0,2,4,3,5)):
    r=doc['results'][k];y=35.8-4.65*j
    text(63,y,('标准化' if j<3 else '原尺度')+f"  {r['tau']:.2f}",11.7,ink,False,'left')
    ax.barh(y,r['K']*.59,left=78,height=2.55,color=teal if j<3 else '#58768c')
    text(79+r['K']*.59,y,f"{r['K']-r['forest']['upper']} / {r['K']} ",11.7,ink,True,'left')
text(63,7.2,'五次线性训练在两种尺度、三档预算下均无告警。',11.3,gray,False,'left')
text(63,3.5,'跨条件共 143 条阳性，来自 86 条释义，全部保留。',11.3,gray,False,'left')
for ext,meta in [('pdf',{'CreationDate':None}),('svg',{'Date':None}),('png',{})]:
    p=H/('text-forest.'+ext);fig.savefig(p,dpi=150,metadata=meta)
    if ext=='svg':p.write_bytes(('\n'.join(x.rstrip() for x in p.read_text(encoding='utf8').splitlines())+'\n').encode())
