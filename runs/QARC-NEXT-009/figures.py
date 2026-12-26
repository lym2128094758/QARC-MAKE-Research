"""Replot review figures from the unified archive evidence JSON."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from audit_common import dump, load

BLUE, TEAL, GRAY = '#23568c', '#067b73', '#51606b'


def write(fig, path):
    fig.savefig(path, dpi=160, facecolor='white', bbox_inches='tight')
    plt.close(fig)


def prevalence(evidence, out):
    rows = load(evidence/'table2b.json')
    rows = [r for r in rows if r['scope']=='0.20' and r['query_family']=='top' and r['mapping']!='native']
    formal = load(evidence/'formal-published-summary.json')
    rows.append(formal)
    labels = []
    fig,ax = plt.subplots(figsize=(8.8, 4.8),layout='constrained')
    for i,r in enumerate(rows):
        x,lo,hi = (100*r[k] for k in ('K_D','K_D_lo','K_D_hi'))
        color = TEAL if r.get('frozen') else BLUE
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],marker='o',capsize=3,color=color)
        labels.append(f'{r["dataset"]} · {r["model"]} · {r["mapping"]}   {r["K"]}/{r["D"]}')
    ax.set_yticks(range(len(rows)),labels)
    ax.invert_yaxis()
    ax.set_xlabel('L0 hidden among singleton-eligible bundles, % (Wilson 95% CI)')
    ax.set_title('Top-4, τ=.20  |  archived exploration and the frozen estimate',loc='left')
    ax.grid(axis='x',alpha=.25)
    write(fig,out/'table1-l0.png')


def withdrawal(evidence, out):
    source = load(evidence/'comparison-evidence.json')
    rows = source['table3_withdrawals']
    masks = {(r['dataset'],str(r['budget']),r['policy']):r for r in source['table3'] if r['mask']=='three_deterministic'}
    fig, axes = plt.subplots(1,2,figsize=(9,4),layout='constrained',sharey=True)
    names, markers = ('exact','lowest','violation'), ('o','s','^')
    for axis,dataset in zip(axes,('old','coco'),strict=True):
        for budget,color in zip(('0','1'),(GRAY,TEAL),strict=True):
            for strategy,marker in zip(names,markers,strict=True):
                r = next(r for r in rows if (r['dataset'],r['retained_edit_budget'],r['strategy']) == (dataset,budget,strategy))
                m = masks[dataset,budget,strategy]
                axis.scatter(float(r['mean_withdrawn']),100*m['retained_common_query_coverage'],
                             marker=marker,color=color,alpha=.8,s=56,
                             label=f'{strategy}, δ={budget}')
        axis.set_title('Open Images old (134 bundles)' if dataset=='old' else 'COCO-Stuff (91 bundles)')
        axis.set_xlabel('Mean labels withdrawn')
        axis.grid(alpha=.2)
    axes[0].set_ylabel('Common directly known cells / original query cells, %')
    axes[1].legend(frameon=False,fontsize=8,ncol=2,loc='upper right')
    fig.suptitle('M5  |  three deterministic strategies on their common retained mask',x=.04,ha='left')
    write(fig,out/'table3-withdrawal.png')


def jpeg(evidence,out):
    source = load(evidence/'comparison-evidence.json')
    rows = [r for r in source['table4_coco_jpeg'] if r['quality']!='0']
    fig,ax = plt.subplots(figsize=(7.6,3.7),layout='constrained')
    labels = []
    for i,r in enumerate(rows):
        x,lo,hi = (100*float(r[k]) for k in ('common_D_delta','ci_low','ci_high'))
        color = BLUE if r['track']=='fixed_clean' else TEAL
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]], marker='o',capsize=3,color=color)
        labels.append(f'Q{r["quality"]} · {r["track"]}   n={r["common_D"]}')
    ax.axvline(0,ls='--',color=GRAY,linewidth=1)
    ax.set_yticks(range(len(rows)),labels)
    ax.invert_yaxis()
    ax.set_xlabel('Change from clean, percentage points (paired 95% percentile CI)')
    ax.set_title('COCO-Stuff JPEG  |  same-image common eligibility',loc='left')
    ax.grid(axis='x',alpha=.2)
    write(fig,out/'table4-jpeg.png')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('evidence','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    args=p.parse_args()
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    args.out.mkdir(exist_ok=True)
    prevalence(args.evidence,args.out)
    withdrawal(args.evidence,args.out)
    jpeg(args.evidence,args.out)
