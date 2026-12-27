"""Regenerate paper-ready plots from the CSV ledgers only."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
H=Path(__file__).resolve().parent
def rows(name):
    with (H/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
raw=rows('06_多随机种子原始结果.csv')
summary=rows('seeds.csv')
paired=rows('paired.csv')
mpl.rcParams.update({'font.family':'Microsoft YaHei','svg.fonttype':'none','svg.hashsalt':'qarc002seed','pdf.fonttype':42,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#94A6B1','text.color':'#18344a','axes.labelcolor':'#18344a','xtick.color':'#18344a','ytick.color':'#18344a','font.size':11})
cols=['#006e65','#b5481e','#345286']
def save(fig,n):
    for ext,meta in [('pdf',{'CreationDate':None}),('png',{}),('svg',{'Date':None})]:
        file=H/(n+'.'+ext);fig.savefig(file,dpi=190,metadata=meta)
        if ext=='svg':file.write_bytes(('\n'.join(t.rstrip() for t in file.read_text('utf8').splitlines())+'\n').encode())
    plt.close(fig)
models=['vit','siglip','oidv2']
labels=['ViT-B/32','SigLIP','监督 ResNet-101']
fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for i,(m,label,col,a) in enumerate(zip(models,labels,cols,ax)):
    a.grid(axis='y',lw=.55,color='#dfe9ef');a.set_axisbelow(True)
    a.set_title(label,loc='left',fontweight='bold')
    for j,tr in enumerate(['fixed','drop10','drop20']):
        v=[100*float(r['KD']) for r in raw if r['dataset']=='OI' and r['model']==m and r['track']==tr and r['tau']=='20' and r['method'] in ['crossfit5','delete']]
        a.scatter(j+np.linspace(-.18,.18,len(v)),v,c=col,alpha=.64,s=17,lw=0)
        a.hlines(np.mean(v),j-.27,j+.27,color='#152b3b',lw=1.7)
    a.axhline(next(100*float(r['KD']) for r in raw if r['dataset']=='OI' and r['model']==m and r['track']=='fixed' and r['tau']=='20' and r['method']=='base'),color='#425668',linestyle='--',lw=1)
    a.set_xticks(range(3),['改折\n10 次','删边 10%\n30 次','删边 20%\n30 次'])
    a.set_ylim(bottom=0)
    if not i:a.set_ylabel('条件告警率 K/D（%）')
save(fig,'seed-rates')
fig,ax=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
for i,(m,label,col,a) in enumerate(zip(models,labels,cols,ax)):
    a.set_title(label,loc='left',fontweight='bold')
    for tr,cc,mark,lab in [('drop10','#345286','o','删边 10%'),('drop20','#b5481e','s','删边 20%')]:
        group=[r for r in summary if r['dataset']=='OI' and r['model']==m and r['tau']=='20' and r['metric']=='KD' and r['track']==tr]
        series=lambda k:np.array([float(r[k]) for r in group])
        a.plot(series('prefix'),100*series('mean'),color=cc,lw=1.4,marker=mark,ms=5,label=lab)
        a.fill_between(series('prefix'),100*series('t_lo'),100*series('t_hi'),color=cc,alpha=.13,linewidth=0)
    a.grid(axis='y',lw=.55,color='#dfe9ef');a.set_axisbelow(True);a.set_xticks([5,10,20,30])
    a.set_xlabel('累积种子数')
    if not i:a.set_ylabel('平均 K/D（%）');a.legend(frameon=False,loc='best',fontsize=9)
save(fig,'seed-prefix')
fig,ax=plt.subplots(1,2,figsize=(11.8,4.2),layout='constrained')
for i,a in enumerate(ax):
    a.set_title(['A   固定查询下的删边对照','B   随机束与自身前四'][i],fontweight='bold',loc='left')
    part=[r for r in paired if r['method']==['delete','random'][i]]
    yl=[]
    for j,r in enumerate(part):
        lab={'vit':'ViT','rn50':'RN50','oidv2':'ResNet','siglip':'SigLIP','ast':'AST'}[r['model']]
        yl.append((r['dataset']+'   '+lab) if i else lab+'   '+r['track'][4:]+'%')
        lo,v,hi=[float(r[k])*100 for k in ('CI_low','paired_KN','CI_high')]
        a.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,ms=5,color=cols[0] if float(r['p_holm'])<.05 else '#687785')
    a.set_yticks(range(len(part)),yl);a.invert_yaxis();a.axvline(0,color='#8195a3',lw=.8,ls='--');a.grid(axis='x',lw=.5,color='#dfe9ef')
    a.set_xlabel('全队列告警率配对差（百分点）')
save(fig,'paired-cluster')
