"""Rebuild the four-panel evidence dashboard directly from CSV files."""
from pathlib import Path
import csv,collections
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
W=Path(__file__).resolve().parent
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'none','svg.hashsalt':'qarc52','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#A2AEBB','axes.labelcolor':'#243747','text.color':'#173449','xtick.color':'#47596B','ytick.color':'#243747','font.size':10})
assert any(x.name=='Microsoft YaHei' for x in fontManager.ttflist)
navy='#214D6D';red='#AE492F';teal='#007C76';grey='#E5EDF1'
fig,axs=plt.subplots(2,2,figsize=(13.3,9.2));fig.subplots_adjust(left=.1,right=.95,top=.807,bottom=.12,hspace=.62,wspace=.48)
fig.text(.048,.94,'多解普遍出现，真实语义改善仍无法确定',size=21,weight='bold')
fig.text(.05,.897,'A 组按图像估计自然频率。所有动作损失均按原始四个展示位置归一化，负值表示相对原规则改善。',size=11)
def style(ax,title,sub):
 ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=22)
 ax.text(0,1.025,sub,fontsize=9,transform=ax.transAxes,color='#586F7F');ax.set_axisbelow(True);ax.grid(axis='x',color=grey);ax.tick_params(axis='y',length=0)
a=axs[0,0];style(a,'A   自然队列告警率','全部准入图像为分母，线段为精确二项 95% 区间')
for i,r in enumerate([r for r in rows(W/'rates.csv') if r['group']=='A' and r['measure']=='K']):
 s,l,h=[100*float(r[k]) for k in ['share','low','high']]
 a.errorbar(s,1-i,xerr=[[s-l],[h-s]],fmt='o',capsize=5,color=teal,ms=8,lw=2);a.text(h+.12,1-i,f"{s:.2f}%   ({r['count']}/{r['total']})",va='center',fontsize=9)
a.set(xlim=(0,6.4),ylim=(-.6,1.6),yticks=[1,0],yticklabels=['Open Images','COCO'],xlabel='占准入图像百分比')
a=axs[0,1];style(a,'B   新策略减原规则的损失','Open Images A 的 343 个告警，粗线为可识别区间，细线为重抽外端点')
a.axvline(0,color='#879CA9',lw=1)
names=['score','gap','regret','uniform_opt','lowest'];table={r['method']:r for r in rows(W/'050-estimates.csv') if (r['axis'],r['group'],r['b'],r['c'])==('old601','A','1','1')}
for j,k in enumerate(names):
 r=table[k];l,h,ll,hh=[float(r[key]) for key in ('paired_lo','paired_hi','outer025','outer975')]
 a.plot([ll,hh],[4-j]*2,lw=1,color=navy,marker='|');a.plot([l,h],[4-j]*2,color=teal if j else red,lw=5,solid_capstyle='round')
a.set(yticks=range(4,-1,-1),yticklabels=['分数和','冲突贡献','确定性后悔','最优族均匀','低分前缀'],ylim=(-.6,4.6),xlim=(-.5,.5),xlabel='每位置配对差')
a=axs[1,0];style(a,'C   最少撤回集合有多少种','自然组两库 369 个告警，单位为图像')
for i,b in enumerate(['0','1']):
 counts=collections.Counter(int(r['count']) for r in rows(W.parent/'QARC-NEXT-050/membership.csv') if r['cohort']=='A' and r['budget']==b)
 x=np.arange(1,6)+.18*(2*i-1);rect=a.bar(x,[counts[u] for u in range(1,6)],width=.34,color=[navy,teal][i],label=['禁止编辑','允许一次编辑'][i])
 a.bar_label(rect,labels=[str(counts[u]) if counts[u] else '' for u in range(1,6)],padding=2,fontsize=9)
a.set(xticks=range(1,6),ylim=(0,425),xlabel='互异集合数');a.legend(frameon=False,loc='upper right');a.grid(False)
a=axs[1,1];style(a,'D   均匀抽取在哪些条件下次优','事后扩展，每档 3,768 个重复条件，仅比较最坏期望后悔')
z=sum([rows(W.parent/'QARC-NEXT-051'/(n+'-marginal.csv')) for n in ('045','050')],[])
cnt=collections.Counter(int(x['k']) for x in z if x['improve']=='1');ks=[5,8,16,32];bars=a.barh(range(4),[cnt[x] for x in ks],height=.5,color=navy)
a.bar_label(bars,padding=5);a.set(xlim=(0,870),yticks=range(4),yticklabels=['k = '+str(k) for k in ks],xlabel='混合策略严格改善的条件数')
fig.text(.05,.035,'数据来自 NEXT-045、050、051、052。D 图复用相同图像及不同预算，不能解读为独立图像发生率。',size=9,color='#586F7F')
for ext in ['svg','png']:fig.savefig(W/('evidence.'+ext),dpi=155,metadata={'Date':None} if ext=='svg' else {})
