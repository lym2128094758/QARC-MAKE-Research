"""Plot frozen experiment tables without recomputing any statistics."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def charts(evidence,out):
    names={'vit':'ViT-B/32','siglip':'SigLIP','oidv2':'ResNet-101'}
    main=[r for r in read(evidence/'visual-cells.csv') if
          r['dataset']=='common' and r['tau']=='0.20' and r['k']=='4' and r['family'] in ('top','fixed_vit')]
    perturb=read(evidence/'m6-controlled.csv')
    audio=[r for r in read(evidence/'audio-cells.csv') if r['family']=='top' and r['k']=='4']
    fig,(v,a,m)=plt.subplots(1,3,figsize=(15.5,4.1),gridspec_kw={'width_ratios':[1.3,.8,1]},layout='constrained')
    a_names=[]
    for i,r in enumerate(main):
        x,lo,hi=[100*float(r[k]) for k in ('K_D','K_D_lo','K_D_hi')]
        fixed=r['family']=='fixed_vit'
        v.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,color='#2863a2' if fixed else '#08796e')
        a_names.append(f"{names[r['model']]} · {'fixed' if fixed else 'own'} · {r['K']}/{r['D']}")
    v.set_yticks(list(range(len(a_names))),a_names)
    v.set_title('Open Images common graph, τ=.20',loc='left')
    v.set_xlabel('Hidden L0 rate, % (Wilson 95% CI)')
    l=[]
    for i,r in enumerate(audio):
        x,lo,hi=[100*float(r[k]) for k in ('K_D','K_D_lo','K_D_hi')]
        a.errorbar(x,i,xerr=[[max(0,x-lo)],[hi-x]],fmt='o',capsize=3,color='#08796e')
        l.append(f"τ={r['tau']} · {r['K']}/{r['D']}")
    a.set_yticks(list(range(len(l))),l)
    a.set_title('FSD50K own top-4',loc='left')
    a.set_xlabel('Hidden L0 rate, % (Wilson 95% CI)')
    label=[]
    for i,r in enumerate(perturb):
        x,lo,hi=[100*float(r[k]) for k in ('paired_delta','paired_CI_low','paired_CI_high')]
        m.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',capsize=3,
                   color='#2863a2' if r['query']=='fixed_clean' else '#08796e')
        label.append(f"{r['perturbation']} · {'fixed' if r['query']=='fixed_clean' else 'own'} · n={r['common_D']}")
    m.set_yticks(list(range(len(label))),label)
    m.axvline(0,ls='--',linewidth=1,color='#535f67')
    m.set_xlabel('Change, percentage points (paired 95% CI)')
    m.set_title('COCO-Stuff controlled perturbations',loc='left')
    for axis in (v,a,m):
        axis.invert_yaxis()
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='x',alpha=.25)
    out.mkdir(exist_ok=True)
    fig.savefig(out/'next010-results.png',dpi=165,facecolor='white')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('evidence','out'):
        p.add_argument('--'+k,type=Path,required=True)
    arg=p.parse_args()
    charts(arg.evidence,arg.out)
