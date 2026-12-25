"""Run from archive root with matplotlib installed. No model inference."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
mpl.rcParams['svg.hashsalt']='QARC'
import matplotlib.pyplot as plt
from statistics import median
rows=json.loads(Path('evidence/timings.json').read_bytes())['rows']
s=json.loads(Path('evidence/windows-summary.json').read_bytes())['stats']
fig,axs=plt.subplots(2,2,figsize=(11,7.6),layout='constrained')
fig.suptitle('QARC  /  Synthetic CPU validation',fontsize=18)
colors=['#006B62','#BB4C22','#425987']
for ax,subset,title,xlab in [(axs[0,0],rows[:4],'Increasing chain, 20 nodes','Displayed labels'),(axs[0,1],rows[4:7],'Sparse forest, 4 labels','Nodes'),(axs[1,0],rows[6:],'Withdrawals, 601-node forest','Displayed labels')]:
    xx=[r['input']['graph']['n'] if xlab=='Nodes' else r['query_size'] for r in subset]
    keys=['budget1_matching','budget1_enumeration'] if ax==axs[1,0] else ['l0_matching','l0_enumeration','l0_milp']
    for k,label,c in zip(keys,['Matching','Enumeration','MILP'],colors):
        ys=[median(r['timings'][k]['milliseconds']) for r in subset]
        ax.plot(xx,ys,'o-',label=label,color=c)
    ax.set(xticks=xx,yscale='log',title=title,xlabel=xlab,ylabel='Median ms, 7 trials (log)')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.18)
ax=axs[1,1]
h=[s[k+'_hidden'] for k in ('old','new')]
d=[s[k+'_den'] for k in ('old','new')]
ax.bar(['Legacy','Revised'],h,color=colors[1::-1],width=.52)
for i,(a,b) in enumerate(zip(h,d)):ax.text(i,a+3,f'{a} / {b} eligible',ha='center')
ax.set(title='Hidden events, 1,375 synthetic cases',ylabel='Event count',ylim=(0,155))
fig.savefig('figures/synthetic.svg',metadata={'Date':None})
