"""Recreate the two exploratory comparisons from counts. All labels editable in SVG."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'svg.fonttype':'none','svg.hashsalt':'016b','pdf.fonttype':42,'text.color':'#152d40',
    'xtick.color':'#405566','ytick.color':'#203746','axes.titlecolor':'#152d40'})
def read(file):
    with (H/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
forests=read('forests.csv')
radii=read('radius.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.5))
fig.subplots_adjust(left=.122,right=.97,bottom=.21,top=.76,wspace=.55)
for ax,title,subtitle,limit in [
    (a,'A   Loss of original positives','One shared forest across all primary cells',190),
    (b,'B   False inclusions by the global rule','SigLIP on 545 labels, singleton radius 0.15',325)]:
    ax.set_title(title,weight='bold',fontsize=13,pad=34,loc='left')
    ax.text(0,1.08,subtitle,transform=ax.transAxes,color='#526474')
    ax.set_xlim(0,limit)
    ax.grid(axis='x',lw=.65,color='#dce4e8')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_ylim(-.65,4.3)
    ax.set_yticks([3.85,3.1,2.35,1.25,.5,-.25])
    ax.set_xlabel('Condition records',labelpad=9,color='#385266')
    ax.axhline(1.8,color='#dce4e8',lw=.65)
for ax,labels in [(a,['First','Last','Best']), (b,['Own / 5-fold','Fixed / 5-fold','Fixed / native'])]:
    ax.set_yticklabels(labels*2)
for i,ds in enumerate(['old601','common']):
    for j,(policy,mode) in enumerate(zip(['first','last','opt-primary'],['archive-own','fivefold-fixed','native-fixed'])):
        y = 3.85-2.6*i-.75*j
        group=[r for r in forests if r['forest']==policy and r['source']=='010' and r['graph']==ds]
        n=sum(int(r['lost']) for r in group)
        t=['0.2','0.3'][i]
        m,=[int(r['threshold_wrong']) for r in radii if r['graph']=='common' and r['model']=='siglip'
           and r['query']==mode and r['tau']==t and r['radius']=='0.15']
        for ax,v in [(a,n),(b,m)]:
            ax.barh(y,v,height=.46,color=(['#829ba9','#496984','#00786a'] if ax==a else ['#496984','#00786a','#b85c27'])[j])
            ax.annotate(str(v),(v,y),xytext=(5,0),textcoords='offset points',va='center',weight='bold')
    a.text(186,2.35-2.6*i,['601 labels\n2,501 positives','545 labels\n1,200 positives'][i],ha='right',va='center',fontsize=9)
    b.text(319,2.35-2.6*i,'τ = '+t+'0',ha='right',va='center',weight='bold')
fig.text(.5,.038,'Exploratory replay  /  Open Images validation  /  First and last use parent MID order. Best is a retrospective bound.',ha='center',fontsize=9,color='#526474')
for ext,meta in [('png',{}),('svg',{'Date':None}),('pdf',{'CreationDate':None})]:
    out=H/('comparisons.'+ext)
    fig.savefig(out,dpi=200,metadata=meta)
    if ext=='svg':
        out.write_bytes((''.join(s.rstrip()+'\n' for s in out.read_text(encoding='utf8').splitlines())).encode())
print('Saved PNG, editable SVG and PDF.')
