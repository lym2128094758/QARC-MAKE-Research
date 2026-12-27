"""Regenerate descriptive tables, conditional paired analysis and publication panels."""
from study import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def readtable(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def summary(a):
    a=np.array(a,float)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(np.median(a)),
        p025=float(np.quantile(a,.025)),p975=float(np.quantile(a,.975)),minimum=float(a.min()),maximum=float(a.max()),zero=int(np.sum(a==0)))
def condition(tag,out,hold,cfg):
    pack=read(out/'assignments.json');eval_ids=pack['splits'][0]['heldout'];assert pack['splits'][0]['seed']==42
    by={k:i for i,k in enumerate(eval_ids)}
    records=read(E/(tag+'.json'))['records']
    keys=[by.get(r[1],600) for r in records]
    counts=np.bincount(keys,minlength=601)[:600]
    choices={r['hash']:r['lost'] for r in pack['forests']}
    losses={r['method']:np.bincount(np.array(keys)[choices[r['forest_sha']]],minlength=601)[:600] for r in hold if r['seed']=='42'}
    rng=np.random.default_rng(cfg['seed']);draw=rng.integers(600,size=(cfg['bootstrap'],600),dtype=np.int32)
    K=counts[draw].sum(axis=1)
    pairs=[]
    for alt in ['first','last']:
        delta=losses['trained']-losses[alt];d=delta.sum();observed=d/counts.sum()
        # Exact distribution of the signed sum, dropping zero contributions.
        ways=Counter({0:1})
        for z in delta[delta!=0]:
            nxt=Counter()
            for val,k in ways.items():nxt[val+z]+=k;nxt[val-z]+=k
            ways=nxt
        p=sum(v for k,v in ways.items() if abs(k)>=abs(d))/sum(ways.values())
        diff=delta[draw].sum(axis=1)
        lo,hi=np.percentile(diff[K>0]/K[K>0],[2.5,97.5])
        pairs.append(dict(graph=tag,split_seed=42,baseline=alt,n_images=600,images_with_original_K=int(np.count_nonzero(counts)),
            original_K=int(counts.sum()),nonzero_clusters=int(np.count_nonzero(delta)),delta=float(observed),relative=float(d/losses[alt].sum()),ci_low=float(lo),ci_high=float(hi),
            empty=int(sum(K==0)),p_raw=p))
    return pairs
def main():
    begin=dt();t0=time.perf_counter();cfg=read(H/'stats-plan.json')
    summaryrows=[];holdsummary=[];paired=[];figures={}
    for tag in plan['scope']:
        out=next((H/'evidence').glob(tag+'-*'))
        boot=readtable(out/'bootstrap.csv');hold=readtable(out/'holdout.csv')
        paired+=condition(tag,out,hold,cfg)
        measures=['K','shared','per_cell','extra','shared_rate','per_cell_rate','extra_rate','active_tie_count']
        for m in measures:summaryrows.append(dict(graph=tag,metric=m,**summary([r[m] for r in boot])))
        for seed in plan['holdout']['seeds']:
            sel=[r for r in hold if int(r['seed'])==seed]
            one={r['method']:int(r['test_loss']) for r in sel}
            rnd=np.array([v for k,v in one.items() if k.startswith('random_')])
            h=dict(graph=tag,seed=seed,K=int(sel[0]['K']),**{k:one[k] for k in ('trained','trained_last','first','last','oracle')},
              random_mean=float(rnd.mean()),random_sd=float(rnd.std(ddof=1)),random_min=int(rnd.min()),random_max=int(rnd.max()))
            holdsummary.append(h)
        figures[tag]={k:summary([100*float(r[k]) for r in boot]) for k in ['per_cell_rate','shared_rate','extra_rate']}
    ordered=sorted(paired,key=lambda p:p['p_raw']);z=0
    for j,p in enumerate(ordered):
        z=min(1,max(z,(len(paired)-j)*p['p_raw']));p['p_holm']=z
    table(H/'cluster-summary.csv',summaryrows);table(H/'paired.csv',paired);table(H/'splits.csv',holdsummary)
    for x in paired:print(x)
    mpl.rcParams.update({'font.family':'Microsoft YaHei','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'forest-long2','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.4),gridspec_kw={'width_ratios':[.88,1.45]})
    fig.subplots_adjust(left=.084,bottom=.18,right=.99,top=.79,wspace=.29)
    ink='#163550';teal='#006E65';orange='#B5481E';grey='#60788D'
    for ax in axes:
        ax.set_axisbelow(True);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#b2c6ce')
        ax.tick_params(length=0,labelsize=11,pad=7,colors=ink)
    ax=axes[0]
    ax.set_title('A   重新选父后的损失率分布',loc='left',size=14,weight='bold',color=ink,pad=31)
    for i,(tag,label,col,mk) in enumerate([('common','545 节点',teal,'o'),('old601','601 节点',orange,'s')]):
        for j,k in enumerate(['shared_rate','per_cell_rate','extra_rate']):
            a=figures[tag][k];y=2-j+.12-.24*i
            ax.errorbar(a['median'],y,xerr=[[a['median']-a['p025']],[a['p975']-a['median']]],color=col,capsize=5,lw=2,fmt=mk,markersize=7,label=label if j==0 else None)
    ax.set_yticks([2,1,0],['共享','逐格','共享额外']);ax.set_ylim(-.49,2.49)
    ax.set_xlim(0,4);ax.set_xticks(range(5));ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.grid(axis='x',color='#d5e2e8');ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,.985),frameon=False,fontsize=10,handlelength=1.4,borderaxespad=0)
    ax.set_xlabel('图像聚类重抽 1,000 次，中位数与中央 95% 范围',labelpad=10,color=ink,fontsize=10)
    ax=axes[1];ax.set_title('B   每次留出 600 张图像的原阳性损失率',loc='left',size=14,weight='bold',color=ink,pad=31)
    for i,(k,label,col,mk) in enumerate([('trained','训练选父',teal,'o'),('first','首父',grey,'s'),('last','末父',orange,'^'),('oracle','留出事后最优',ink,'x')]):
        x=np.array([j+(j>=5)*.55+(i-1.5)*.12 for j in range(10)])
        y=[100*r[k]/r['K'] for r in holdsummary]
        ax.scatter(x,y,color=col,s=43,marker=mk,label=label)
    ax.axvline(4.78,color='#a9bac6',ls='--',lw=1)
    ax.set_xticks([j+(j>=5)*.55 for j in range(10)],[str(v) for v in plan['holdout']['seeds']]*2)
    ax.tick_params(axis='x',labelsize=9.5)
    ax.set_yticks([0,5,10,15,20]);ax.set_ylim(-.6,24);ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.grid(axis='y',color='#d5e2e8')
    ax.text(2,22.8,'545 节点',ha='center',color=ink);ax.text(7.55,22.8,'601 节点',ha='center',color=ink)
    ax.legend(ncol=4,loc='lower left',bbox_to_anchor=(0,.985),frameon=False,fontsize=10,handlelength=1,borderaxespad=0,columnspacing=1.45)
    ax.set_xlabel('分组划分种子，两个图共用图像键',labelpad=10,color=ink,fontsize=10)
    for ext,meta in [('svg',{'Date':None}),('pdf',{'CreationDate':None}),('png',{})]:
        file=H/('forest-stability.'+ext);fig.savefig(file,dpi=160,metadata=meta)
        if ext=='svg':put(file,('\n'.join(t.rstrip() for t in file.read_text('utf8').splitlines())+'\n').encode())
    save(H/'analysis-run.json',dict(experiment_id='LONG-002/B-paired',run_id=sha(H/'report.py')[:12],git_commit=git('rev-parse','HEAD'),
        dataset='old OI validation',dataset_version='545 and 601',dataset_hash={tag:sha(next((H/'evidence').glob(tag+'-*'))/'holdout.csv') for tag in plan['scope']},
        model='frozen scores and assignment summaries',model_checkpoint='see graph registries',method='cluster percentile and exact sign distribution',configuration='stats-plan.json',seed=cfg['seed'],
        split='first holdout, 42',sample_count=600,metric_definition='trained minus fixed parent rate',start_time=begin,end_time=dt(),runtime=time.perf_counter()-t0,hardware='Ryzen 9 7845HX CPU',environment=platform.python_version(),exit_status='PASS',output_path='paired.csv',failure_reason=''))
if __name__=='__main__':main()
