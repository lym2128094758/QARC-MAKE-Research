"""Render figures from public evidence only. Counts are evaluation records unless noted."""
import csv,json,gzip,os
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
H=Path(__file__).resolve().parent; E=H/'evidence'; F=H/'figures'
F.mkdir(exist_ok=True)
os.environ['SOURCE_DATE_EPOCH']='0'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.titleweight':'bold','axes.titlepad':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aab7bf',
 'axes.labelcolor':'#273d4a','text.color':'#132e40','xtick.color':'#425767','ytick.color':'#425767',
 'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#dfe6e9','grid.linewidth':.65,
 'xtick.major.size':3,'ytick.major.size':0,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'next016'})
blue='#17649b'; orange='#b34d1c'; teal='#18766c'
def tab(name):
    with (E/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def save(fig,stem):
    for ext in ('pdf','svg','png'):
        fig.savefig(F/f'{stem}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.11)
    path=F/(stem+'.svg')
    path.write_bytes(('\n'.join(x.rstrip() for x in path.read_text(encoding='utf8').splitlines())+'\n').encode())
    plt.close(fig)
def sig():
    s=tab('siglip.csv')
    pp=tab('siglip-paired.csv')
    with gzip.open(E/'siglip.jsonl.gz','rt') as f:
        data=[r for r in map(json.loads,f) if r['t']==.2]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.3,3.6),gridspec_kw={'width_ratios':[1.22,1]},layout='constrained')
    a.set_title('A   Eligibility from the worst path',loc='left')
    b.set_title('B   Events on shared eligible images',loc='left')
    for i,(name,color,ls,lab,marker) in enumerate([('fivefold',blue,'-','Five-fold','o'),('native',orange,'--','Native','s')]):
        v=np.sort([r['M']/(25*2**40) for r in data if r['mode']==name])
        a.step(np.r_[0,v,0.9],np.r_[0,np.arange(1,len(v)+1)/len(v),1],where='post',color=color,lw=2,ls=ls,label=lab)
        rows=[r for r in s if r['recipe']==name]
        a.scatter([2*float(r['tau']) for r in rows],[float(r['D_N']) for r in rows],s=32,marker=marker,c=color,edgecolor='white',zorder=4)
        vals=[int(r['both_K'])+int(r['lost_common' if not i else 'gain_common']) for r in pp]
        xx=np.arange(3)+(i-.5)*.34
        bars=b.bar(xx,[100*v/int(r['common']) for v,r in zip(vals,pp)],width=.32,color=color,label=lab,hatch='///' if i else None,edgecolor='white')
        b.bar_label(bars,labels=[str(v) for v in vals],padding=2,fontsize=9)
    for x in (.3,.4,.6):
        a.axvline(x,color='#90a1a8',lw=.8,ls=':',zorder=0)
    a.set(xlim=(-.01,.90),ylim=(-.02,1.055),xlabel='Conflict threshold  2蟿',ylabel='Eligible images  D / N')
    a.set_xticks([0,.15,.30,.40,.60,.75,.90])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc='center left',frameon=False)
    b.set_xticks(range(3),[f"蟿 = {r['tau']}\nn = {int(r['common']):,}" for r in pp])
    b.set(ylim=(0,15.5),ylabel='Events / shared eligible images')
    b.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    b.legend(loc='upper center',frameon=False,ncol=2)
    save(fig,'siglip')
def multi():
    rows=tab('multi.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,3.5),layout='constrained',gridspec_kw={'width_ratios':[1.45,1]})
    a.set_title('A   Path participation and deletion effects',loc='left')
    b.set_title('B   Minimum withdrawals',loc='left')
    groups=[(ds,t) for ds in ('old601','common') for t in (.15,.2,.3)]
    for j,(key,label,c) in enumerate([('K','Events',blue),('K_conflict_multi','Path touches multi-parent node',teal),('K_lost_any','Lost for at least one deletion',orange)]):
        vals=[sum(int(r[key]) for r in rows if r['dataset']==ds and r['source']=='010' and float(r['tau'])==t) for ds,t in groups]
        xx=np.arange(6)+(j-1)*.235
        bars=a.bar(xx,vals,width=.225,color=c,hatch=['','..','///'][j],edgecolor='white',label=label)
        a.bar_label(bars,padding=2,fontsize=8)
    a.set_xticks(range(6),[f"{'601' if ds=='old601' else '545'}\n{t:.2f}" for ds,t in groups])
    a.set(ylabel='Event records',xlabel='Open Images graph size  /  蟿',ylim=(0,2800))
    a.legend(frameon=False,loc='upper right',fontsize=8)
    r=tab('contracts.csv')
    for i,(label,c,marker) in enumerate([('Strict',blue,'o'),('One edit',orange,'s')]):
        x=[float(v['mean']) for v in r if int(v['delta'])==i]
        b.scatter(x,np.arange(5),c=c,label=label,s=45,marker=marker,zorder=3)
    for j in range(5):
        b.plot([float(r[2*j+i]['mean']) for i in (0,1)],[j,j],lw=1.4,color='#9faeb6')
    b.set_yticks(range(5),['601 路 ViT','COCO 路 ViT','545 路 ViT','545 路 SigLIP','545 路 R101'])
    b.set(xlim=(.75,2.7),ylim=(4.55,-1.25),xlabel='Mean removed from four labels')
    b.legend(frameon=False,loc='upper center',ncol=2,fontsize=8)
    save(fig,'structure')
if __name__=='__main__':
    sig(); multi()
    print('Rendered two figures in PDF, SVG and PNG',mpl.__version__)
