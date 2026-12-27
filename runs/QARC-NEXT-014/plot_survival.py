"""Plot archived M5 coverage loss and exact finite-library expectations."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
COLORS={0:'#1b6481',1:'#ad542b'}
RANDOM_LOSS='#12786f'


def plot(evidence,out):
    with (evidence/'survival.csv').open(encoding='utf8',newline='') as file:
        curve=list(csv.DictReader(file))
    data=json.loads((evidence/'decomposition.json').read_bytes())
    count=defaultdict(lambda:[0,0,0])
    expected=defaultdict(lambda:[0.,0.])
    for r in data['contracts']:
        key=r['delta']
        count[key][0]+=r['contracts']
        count[key][1]+=r['empty_det']
        count[key][2]+=r['image_random_eliminates_det']
    for row in curve:
        key=int(row['delta']),int(row['draws'])
        expected[key][0]+=float(row['expected_nonempty_contracts'])
        expected[key][1]+=float(row['expected_known_nonempty_contracts'])
    plt.rcParams.update({'svg.hashsalt':'qarc-next-014','svg.fonttype':'none','font.size':10})
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.2),layout='constrained',gridspec_kw={'width_ratios':[1,1.5]})
    for delta in (0,1):
        _,early,late=count[delta]
        a.barh(delta,early,color='#75858b')
        a.barh(delta,late,left=early,color=RANDOM_LOSS)
        a.text(early/2,delta,str(early),ha='center',va='center',color='white')
        a.text(early+late/2,delta,str(late),ha='center',va='center',color='white')
        for metric,style in ((0,'-'),(1,'--')):
            x=list(range(51))
            values=[100*expected[delta,n][metric]/count[delta][0] for n in x]
            b.plot(x,values,style,color=COLORS[delta],linewidth=2,label=f'δ={delta} · '+('any label' if metric==0 else 'known label'))
    a.set_yticks([0,1],['Strict · δ=0','Budgeted · δ=1'])
    a.set_ylim(1.6,-.6)
    a.set_xlim(0,395)
    a.set_xlabel('Image–contract evaluations')
    a.set_title('A  Where the common mask becomes empty',loc='left',fontsize=11)
    a.legend(handles=[plt.Rectangle((0,0),1,1,color='#75858b',label='Deterministic intersection'),
         plt.Rectangle((0,0),1,1,color=RANDOM_LOSS,label='After including random draws')],
         loc='lower center',bbox_to_anchor=(.5,-.44),frameon=False,fontsize=9)
    b.set_xlim(0,50)
    b.set_ylim(-1,85)
    b.set_xlabel('Number of random draws included in intersection')
    b.set_ylabel('Expected contracts with a retained label (%)')
    b.set_title('B  Survival across the archived draws',loc='left',fontsize=11)
    b.legend(loc='upper right',frameon=False,fontsize=9)
    b.grid(alpha=.23)
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('M5 retained-label coverage · 378 image–contracts per withdrawal budget',fontsize=13)
    out.mkdir(parents=True,exist_ok=True)
    vector=out/'m5-survival.svg'
    fig.savefig(vector,metadata={'Date':None})
    vector.write_bytes(b'\n'.join(line.rstrip() for line in vector.read_bytes().splitlines())+b'\n')
    fig.savefig(out/'m5-survival.png',dpi=170,facecolor='white',metadata={'Software':'QARC'})
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=HERE/'evidence')
    p.add_argument('--out',type=Path,default=HERE/'figures')
    a=p.parse_args()
    plot(a.evidence,a.out)
