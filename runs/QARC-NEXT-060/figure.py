"""Figure 4 research companion. All panels relate to the same locked natural A image set."""
import csv,os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
H=Path(__file__).resolve().parent
p=Path('C:/Windows/Fonts/msyh.ttc')
if p.exists():fontManager.addfont(p);family=FontProperties(fname=str(p)).get_name()
else:family='Noto Sans CJK SC'
mpl.rcParams.update({'font.family':family,'svg.fonttype':'path','svg.hashsalt':'q060','axes.unicode_minus':False,'font.size':10,'text.color':'#183149','axes.labelcolor':'#183149','xtick.color':'#52677C','ytick.color':'#183149','axes.edgecolor':'#D8E0E8'})
def read(file):return list(csv.DictReader((H/(file+'.csv')).open()))
stats=read('action');qual=read('quality');probs=read('probability')
names=['最少撤回','最低分优先','最大违规优先','随机 50 次','穷举 24 序']
m=['exact','lowest','violation','random50','uniform24']
colors=['#006F73','#D46A32','#4B5EAC','#6B8496','#355267']
for b in [1,0]:
 cell='50/A/old601/vit/z/own/'+str(b)
 data=[next(r for r in stats if r['cell']==cell and r['method']==k) for k in m]
 q=next(r for r in qual if r['cell']==cell and r['method']=='exact' and r['scheme']=='A')
 p=[r for r in probs if r['cell']==cell]
 def vals(k):return np.array([float(r[k]) for r in data])
 fig=plt.figure(figsize=(13.6,9.5),facecolor='white')
 fig.text(.045,.947,'图 4    撤回数量、展示覆盖与可识别的质量',fontsize=21,weight='bold')
 fig.text(.046,.901,'Open Images 自然 A 组  /  ViT-B/32  /  343 张告警图像  /  每图 4 个查询位置  /  '+('最多编辑 1 项' if b else '不允许编辑')+'  /  τ = 0.20，ε = 0.10',fontsize=12)
 fig.text(.046,.849,'三种确定策略与 50 个随机输出共同保留 0 个位置，原口径 F1 和宏 mAP 均不可估计。以下质量均为替代分析。',fontsize=12,color='#943B20')
 def ax(x,y,w,h,title):
  z=fig.add_axes([x,y,w,h]);z.set_title(title,loc='left',fontsize=12,pad=13,weight='bold')
  z.spines[['top','left','right']].set_visible(False);z.set_axisbelow(True);z.grid(axis='x',color='#E0E7EF',lw=.65)
  z.tick_params(length=0,pad=6);z.set_ylim(4.52,-.52);z.set_yticks(range(5),names)
  return z
 z=ax(.134,.537,.31,.228,'A   平均撤回数与区间  /  343 张图')
 z.set_xlim(0,4);z.set_xticks([0,1,2,3,4])
 for i,r in enumerate(data):
  v=float(r['withdraw']);lo=float(r['bootstrap_withdraw_low']);hi=float(r['bootstrap_withdraw_high'])
  z.plot([lo,hi],[i,i],color=colors[i],lw=2.3);z.scatter(v,i,color=colors[i],s=44,zorder=3);z.text(hi+.07,i,'%.2f'%v,va='center',fontsize=10)
 z=ax(.606,.537,.34,.228,'B   展示覆盖率、空输出率  /  1,372 个位置、343 张图')
 z.set_xlim(0,1.32);z.set_xticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
 for i,r in enumerate(data):
  c=float(r['coverage']);e=float(r['empty']);z.barh(i,c,.34,color=colors[i]);z.text(c+.02,i,f'{c:.1%}',va='center');z.text(1.04,i,'空 %.1f%%'%(e*100),va='center')
 z=ax(.134,.236,.31,.209,'C   已知正例、负例的保留率  /  258 正、38 负')
 z.set_xlim(0,1.22);z.set_xticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
 for i,r in enumerate(data):
  for d,tag,c in [(-.13,'keep_positive','#006F73'),(.13,'keep_negative','#C46231')]:
   v=float(r[tag]);z.barh(i+d,v,.16,color=c);z.text(v+.018,i+d,f'{v:.1%}',fontsize=8,va='center',color=c)
 z=ax(.606,.236,.34,.209,'D   全位置动作风险界  /  方点为 296 个已知位置的损失')
 z.set_xlim(0,1.32);z.set_xticks([0,.25,.5,.75,1])
 for i,r in enumerate(data):
  lo,hi,k=map(float,[r['lo'],r['hi'],r['known_loss']]);z.plot([lo,hi],[i,i],lw=4,solid_capstyle='round',color=colors[i]);z.scatter(k,i,marker='s',s=50,color='#122D40',edgecolor='white',zorder=3)
  z.text(1.31,i,f'{lo:.3f} – {hi:.3f}',ha='right',va='center',fontsize=9)
 fig.text(.046,.157,'E   三确定策略共同已知位置',weight='bold',fontsize=11)
 fig.text(.315,.157,'阈值 F1 %.4f（%d 个位置）    宏 mAP %.4f（%d 类，共 %d 个位置）    共同位置仍有 %d 项未知'%(float(q['known_f1']),int(float(q['known_f1_n'])),float(q['known_map']),int(q['ap_classes']),int(float(q['ap_positions'])),int(float(q['unknown']))),fontsize=10)
 fig.text(.046,.116,'A 为按图重抽 2,000 次的百分位区间。C 上条为已知正例，下条为明确负例。D 的横线为相容真值的损失范围，与抽样区间含义不同。',fontsize=10)
 fig.text(.046,.078,'E 中三个策略的结果相同，适用范围限于共同已知位置。每次随机抽取只占单图权重的一部分，枚举顺序按排列等权。',fontsize=10)
 fig.text(.046,.04,'单次与三确定策略相交时，预计 %.2f 张图仍有共同位置。独立抽取 50 次后，预计只剩 %.3g 张。'%(float(p[0]['expected_nonempty_contracts']),float(p[-1]['expected_nonempty_contracts'])),fontsize=10)
 for ext in ['svg','png']:fig.savefig(H/f'figure4-b{b}.{ext}',dpi=155,metadata={'Date':None} if ext=='svg' else {})
 plt.close(fig)
