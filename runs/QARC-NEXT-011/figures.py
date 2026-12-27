"""Render the three release-review figures from independent JSON only."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from io11 import read

BLUE='#205e91'
TEAL='#067d70'
BRICK='#a54830'
GRAY='#52606b'
INK='#17242e'
NAMES={'vit':'ViT-B/32','rn50':'RN50','siglip':'SigLIP','oidv2':'ResNet-101','ast':'AST'}
FORMATS=('pdf','png')


def labeled_axis(ax, label, labels):
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_xlabel(label)
    ax.grid(axis='x',alpha=.23)
    ax.spines[['right','top','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=5)


def final(fig,out,name):
    for extension in FORMATS:
        fig.savefig(out/f'{name}.{extension}',dpi=190,bbox_inches='tight',facecolor='white',
                    metadata={'Creator':'QARC-NEXT-011 independent reproduction',**({'CreationDate':None} if extension=='pdf' else {})})
    plt.close(fig)


def forest(ax,rows,label,formatter):
    labels=[]
    for i,r in enumerate(rows):
        n=r['counts']['D']
        k=r['counts']['K']
        labels.append(f'{formatter(r)}    {k}/{n}')
        if not n:
            ax.text(.05,i,'NA',transform=ax.get_yaxis_transform(),color=GRAY,va='center')
            continue
        x=100*r['K_D']
        lo,hi=[100*v for v in r['K_D_Wilson95']]
        f=r.get('family','top')
        color=BLUE if f=='fixed_vit' else TEAL if f=='top' else GRAY
        ax.errorbar(x,i,xerr=[[max(0,x-lo)],[max(0,hi-x)]],fmt='o',color=color,capsize=2.7,ms=4.5)
    labeled_axis(ax,label,labels)


def figure3(data,out):
    current=data['L0']
    archived=data['verified_reuse']
    oi=[r for r in current if r['dataset']=='common' and r['tau']=='0.20' and r['k']==4 and r['family'] in ('top','fixed_vit')]
    co=[r for r in archived if r['dataset']=='coco' and r['k']==4 and r['tau']=='0.20']
    co+=[r for r in current if r['dataset']=='coco' and r['model']=='siglip' and r['k']==4 and r['tau']=='0.20' and r['family']=='top']
    au=[r for r in current if r['dataset']=='audio' and r['family']=='top' and r['k']==4]
    checks=[r for r in current if r['dataset']=='old601' and r['model']=='siglip' and r['tau']=='0.20'
            and (r['family']!='top' or r['k'] in (1,2,8))]
    checks+=[dict(r,family='top') for r in archived if r['dataset']=='old601' and r['tau']=='0.20']
    fig,axes=plt.subplots(2,2,figsize=(10.7,7.3),layout='constrained')
    label='Hidden exposure among eligible bundles, %'
    forest(axes[0,0],oi,label,lambda r:f"{NAMES[r['model']]} · {'fixed' if r['family']=='fixed_vit' else 'own'}")
    forest(axes[0,1],co,label,lambda r:NAMES[r['model']])
    forest(axes[1,0],au,label,lambda r:f"AST · τ={r['tau']}")
    forest(axes[1,1],checks,label,lambda r:f"Top {r['k']}" if r['family']=='top' else r['family'].replace('_',' '))
    for ax,title in zip(axes.ravel(),('A  Open Images common graph · τ=.20','B  COCO-Stuff own top-4 · τ=.20',
                                      'C  FSD50K own top-4','D  Open Images 601 · SigLIP query controls · τ=.20'),strict=True):
        ax.set_title(title,color=INK,loc='left',pad=8)
    fig.suptitle('Figure 3  |  Conditional L0 exposure with Wilson 95% intervals',color=INK,fontsize=15)
    final(fig,out,'figure-3-hidden-exposure')


def figure4(data,out):
    records=[r for r in data['M5'] if r['dataset']=='common']
    panels=[('vit','ViT-B/32'),('siglip','SigLIP'),('oidv2','ResNet-101')]
    colors={'exact':TEAL,'lowest':BRICK,'violation':BLUE,'random':GRAY}
    symbols={0:'s',1:'o'}
    fig,axes=plt.subplots(2,3,figsize=(10.8,6.5),layout='constrained',sharex='col')
    for col,(model,model_title) in enumerate(panels):
        for r in [x for x in records if x['model']==model]:
            method=r['method']
            x=r['mean_withdrawn']
            style=dict(color=colors[method],marker=symbols[r['delta']],edgecolors='white',linewidth=.35,s=57,alpha=.85)
            axes[0,col].scatter(x,100*r['per_policy_known_bundle_coverage'],**style)
            eligible=r['deterministic_common_f1']
            if eligible is not None:
                axes[1,col].scatter(x,100*eligible,**style)
        m=[x for x in records if x['model']==model]
        axes[0,col].set_title(f'{model_title} · n={m[0]["images"]}',loc='left',color=INK)
        masks=[r['mask_counts']['common_deterministic_cells'] for r in m if r['method']=='exact']
        axes[1,col].text(.02,.04,'Known common cells: '+ ' / '.join(map(str,masks))+'\nMacro AP: NA',
                         fontsize=8,va='bottom',transform=axes[1,col].transAxes,color=GRAY)
        axes[1,col].set_xlabel('Mean labels withdrawn')
        for row in range(2):
            axes[row,col].grid(alpha=.22)
            axes[row,col].set_ylim(-2,104)
            axes[row,col].spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('Bundles with a retained known label, %')
    axes[1,0].set_ylabel('Micro F1 on deterministic common mask, %')
    handles=[Line2D([],[],marker='o',ls='',color=c,label=m) for m,c in colors.items()]
    handles.extend(Line2D([],[],marker=m,ls='',color=GRAY,label=f'δ={d}') for d,m in symbols.items())
    axes[0,2].legend(handles=handles,ncol=2,loc='upper right',frameon=False,fontsize=7)
    fig.suptitle('Figure 4  |  Minimum withdrawal and available annotation coverage',color=INK,fontsize=15)
    final(fig,out,'figure-4-withdrawal')


def figure5(data,out):
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.45),layout='constrained',sharex=True)
    for ax,kind,title in zip(axes,('JPEG','controlled'),('A  Actual JPEG encoding','B  Controlled image noise and blur'),strict=True):
        result=[r for r in data['M6'] if r['kind']==kind]
        label=[]
        for i,r in enumerate(result):
            v=100*r['delta']
            l,h=[100*x for x in r['ci']]
            fixed=r['query']=='fixed_clean'
            ax.errorbar(v,i,xerr=[[max(0,v-l)],[max(0,h-v)]],fmt='o',color=BLUE if fixed else TEAL,ms=5,capsize=3)
            label.append(f"{r['level']} · {'fixed' if fixed else 'own'} · n={r['common_D']}")
        ax.axvline(0,color=GRAY,ls='--',lw=.8)
        ax.set_xlim(-1.85,1.95)
        labeled_axis(ax,'Change from clean, percentage points',label)
        ax.set_title(title,color=INK,loc='left',pad=8)
    fig.suptitle('Figure 5  |  COCO-Stuff paired differences with 95% bootstrap intervals',color=INK,fontsize=15)
    final(fig,out,'figure-5-perturbations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data=read(a.json)
    plt.rcParams.update({'font.size':9.5,'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42})
    figure3(data,a.out)
    figure4(data,a.out)
    figure5(data,a.out)
    print('Figure 3–5 rendered as PDF and PNG',flush=True)
