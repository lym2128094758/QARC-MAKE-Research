"""Reproducible, label-preserving figures. No original images or raw test inputs."""
from pathlib import Path
import json,csv,math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.font_manager import FontProperties
H=Path(__file__).resolve().parent
O=H.parents[1]/'paper/internal-v1/figures'
F=H.parent/'QARC-NEXT-016/followup'
mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'qarc17',
                      'axes.unicode_minus':False,'hatch.linewidth':1})
navy='#14304b'; teal='#006e65'; orange='#b5481e'; gray='#536879'; light='#edf3f5'
def canvas(height):
    fig=plt.figure(figsize=(11.6,height))
    ax=fig.add_axes([0,0,1,1],xlim=(0,116),ylim=(0,height*10))
    ax.axis('off')
    return ax
def text(x,y,t,size=13,color=navy,bold=False,align='center',**kw):
    ax.text(x,y,t,ha=align,va='center',fontsize=size,color=color,weight='bold' if bold else 'regular',**kw)
def box(x,y,w,h,t,c=navy,bg=light,size=13):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.08,rounding_size=.5',fc=bg,ec=c,lw=1.05))
    text(x,y,t,size,c,True)
def arrow(a,b,c,active=True):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=17,lw=2 if active else 1.4,
                                 linestyle='-' if active else '--',color=c))
def save(n):
    for ext,meta in [('pdf',{'CreationDate':None}),('svg',{'Date':None}),('png',{})]:
        p=O/(n+'.'+ext)
        ax.figure.savefig(p,metadata=meta,dpi=160)
        if ext=='svg':
            p.write_bytes(('\n'.join(t.rstrip() for t in p.read_text(encoding='utf8').splitlines())+'\n').encode())
    plt.close(ax.figure)
    print(n)
def table(n):
    with (F/(n+'.csv')).open(encoding='utf8') as f: return list(csv.DictReader(f))
cases=json.loads((H/'cases.json').read_text(encoding='utf8'))['records']
ax=canvas(4.15)
for i,r in enumerate(cases[:2]):
    x=29+58*i
    assert r['parent']==[303,370][i] and r['child']==64 and r['edit']==[218,525][i] and r['joint']==2
    text(x,39,('A   图像  ' if not i else 'B   图像  ')+r['key'],14,navy,True)
    text(x,34.9,'展示节点    '+'  ·  '.join(map(str,r['q'])),12,gray)
    for j,(p,name) in enumerate([(303,'体育器材'),(370,'武器')]):
        a=x-13+26*j
        active=i==j
        c=orange if active else gray
        box(a,29.4,22,5,str(p)+'   '+name,c,'#fff1e8' if active else 'white')
        arrow((a,26.7),(x+(2*j-1)*2,18.9),c,active)
        text(a,22.5,'必要边' if active else '另一父边',11.7,c,active)
    box(x,16,21,5,'64   弓箭',teal,'#e7f6f2',14)
    text(x,9.4,f"删去 {r['parent']} → 64 后，只需修改",13,navy)
    text(x,5.6,['218   棒球棒','525   平衡木'][i],15,teal,True)
ax.plot([58,58],[4,40],color='#c7d6df',lw=1)
text(58,1.5,'实线为维持原告警所必需的边。虚线仅标出同一子节点的另一条入边。',11.2,gray)
save('parents')
ax=canvas(3.65)
text(2,33.3,'A   固定一对可达端点',15,navy,True,'left')
text(58,33.3,'B   逐个查询时的端点活动半径',15,navy,True,'left')
for x,t in [(7,'u'),(28,'v')]:
    box(x,23,7,5,t,teal,'#e7f6f2',16)
arrow((11,23),(24,23),teal)
text(17.5,26.7,'容差和 d(u,v)',11.5,gray)
box(44,23,7,5,'q',orange,'#fff1e8',16)
text(26,16.2,'冲突量   '+r'$g_{uv}=C_v-C_u-d(u,v)$',14,navy,True)
text(26,10.6,'当查询束至少有三个不同标签时，',12.4,gray)
text(26,6.9,'每对端点之外都能找到一个查询点。',12.4,gray)
for x,h in zip([67,81,91,106],['单查对象','父端 u','子端 v','所需上界']):
    text(x,27.4,h,12.6,gray,True)
for j,(lab,a,b,t) in enumerate([('端点外的 q','τ','τ',r'$g_{uv}\leq 2\tau$'),('若 u 在束中','r','τ',r'$g_{uv}\leq \tau+r$'),('若 v 在束中','τ','r',r'$g_{uv}\leq \tau+r$')]):
    y=21.8-6*j
    ax.add_patch(Rectangle((57,y-2.6),58,5.2,fc=['#edf3f5','#f6f8f9','#f6f8f9'][j],ec='none'))
    for x,h in zip([67,81,91,106],[lab,a,b,t]):
        text(x,y,h,13.2,orange if h=='r' else navy,h=='r')
text(86,3,'所有适用行同时成立，才通过这对端点的检查。',12,teal,True)
ax.plot([53,53],[3,34],color='#c7d6df',lw=1)
save('eligibility')
ax=canvas(4.18)
for j,g in enumerate(['old601','common']):
    data=[r for r in table('optima') if r['graph']==g]
    z=next(r for r in data if r['scope']=='primary')
    f=[r for r in table('forests') if r['graph']==g and r['source']=='010']
    active={a['cell'] for a in f}
    vals=[sum(int(a['lost']) for a in f if a['forest']==p) for p in ['first','last','opt-primary']]
    vals+=[sum(int(r['min_loss']) for r in data if r['scope'].startswith('cell-') and r['scope'][5:] in active),0]
    assert vals[2]==int(z['min_loss'])
    x=20+49*j
    text(x+21,39.3,(['A   601 节点','B   545 节点'][j])+f"   /   原阳性 {int(z['K']):,} 条",14,navy,True)
    for tick in [0,40,80,120,160]:
        a=x+tick*.23
        ax.plot([a,a],[6.5,35.8],lw=.7,color='#d9e3e8',zorder=0)
        text(a,4.6,str(tick),11.6,gray)
    for i,(label,v) in enumerate(zip(['固定首父','固定末父','全图共享最优','逐格最优合计','逐条选父'],vals)):
        y=33-5.9*i
        if j==0:text(x-2,y,label,12.7,navy,i==2,'right')
        col=[gray,gray,orange,teal,teal][i]
        ax.barh(y,v*.23,left=x,height=3.25,color=col,hatch=['','///','','...',''][i],edgecolor='white')
        text(x+v*.23+1.2,y,str(v),13.5,col,True,'left')
    text(x+19,1.3,'失去的原阳性记录数',11.7,gray)
save('forest')
