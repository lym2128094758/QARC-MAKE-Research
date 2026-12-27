"""Dedicated plots of archived aggregate vs same-ID runs. Paired differences only for same-ID."""
import json,csv,sys,math
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
H=Path(__file__).resolve().parent
def obj(n):return json.loads((H/n).read_bytes())
def table(n):return list(csv.DictReader((H/n).open()))
def save(n):
 plt.savefig(H/(n+'.svg'),bbox_inches='tight',metadata={'Date':None});plt.savefig(H/(n+'.png'),dpi=175,bbox_inches='tight');plt.close()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','axes.titlelocation':'left','axes.titleweight':'bold','axes.grid':True,'grid.color':'#dce3e6','grid.linewidth':.6,'axes.axisbelow':True,'svg.hashsalt':'QARC058'})
navy='#173757';teal='#00786e';rust='#b24e23';cols=[navy,teal,rust,'#8361a0']
rates=table('rates.csv');old=obj('historical.json');new=obj('m5_eval_results.json')
fig,ax=plt.subplots(figsize=(9,5));ax.set_title('03    Joint L0 alarms among eligible images  |  Wilson 95% intervals',pad=17)
for j in range(2):
 for i,r in enumerate(rates[j::2]):
  y=5-i+.14-j*.28;x=float(r['rate']);ax.errorbar(x,y,xerr=[[x-float(r['lo'])],[float(r['hi'])-x]],fmt=['s','o'][j],color=cols[j],capsize=3,label=r['cohort'] if i==0 else None)
  ax.text(.069,y,r['K']+' / '+r['D'],va='center',fontsize=8,color=cols[j])
ax.set_yticks(range(5,-1,-1),[r['model']+'   '+str(int(r['tau'])/100) for r in rates[::2]]);ax.xaxis.set_major_formatter(PercentFormatter(1,0));ax.set_xlim(0,.082);ax.legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.26),frameon=False)
save('figure3')
fig,axs=plt.subplots(2,2,figsize=(11,6.8));fig.subplots_adjust(hspace=.54,wspace=.32,bottom=.2,top=.85)
fig.suptitle('04    Withdrawal, evidence coverage and annotated quality',x=.10,ha='left',weight='bold',fontsize=15)
for ax,key,title,ix in zip(axs.ravel(),['wd','cov','f1','map'],['Mean withdrawals per alarm','Retained annotation coverage','Whole-cohort micro F1','Macro AP after score masking'],[1,3,4,5]):
 for j,m in enumerate(['our','low','rand']):
  y=[];x=[]
  for i,(t,r) in enumerate(new.items()):
   y.append(float(old['M5'][i][ix].split(' / ')[j+(ix>3)].strip('%'))/(100 if ix==3 else 1))
   x.append(r['withdrawal_mean'][m] if ix==1 else r['remaining_label_precision'][m]['bundle_coverage'] if ix==3 else r[key][m])
  ax.plot(range(3),y,ls='--',color=cols[j],marker='s',markerfacecolor='white',ms=5)
  ax.plot(range(3),x,color=cols[j],marker='o',ms=4,label=['Minimum','Lowest','Random mean'][j])
 ax.set_title(title,fontsize=11);ax.set_xticks(range(3),['0.15','0.20','0.30']);ax.ticklabel_format(axis='y',useOffset=False)
axs[0,1].yaxis.set_major_formatter(PercentFormatter(1,0));fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,.075),frameon=False)
fig.text(.1,.04,'Dashed squares: archived v1.   Solid circles: same-ID replay.   Horizontal axis: background budget.   Not the 53-way intersection.',fontsize=9)
save('figure4')
pairs=table('pairs.csv');labels=[x[0] for x in old['M6']];names=[v.split('=')[-1].replace(' ','') for v in labels[1:]]
fig,axs=plt.subplots(1,3,figsize=(12,6.3),sharey=True);fig.subplots_adjust(top=.82,bottom=.19,wspace=.14)
fig.suptitle('05    Change in L0 alarms on jointly eligible images',x=.12,ha='left',fontsize=15,weight='bold')
for j,ax in enumerate(axs):
 ax.axvline(0,lw=1,color=navy);ax.set_title('Budget '+['0.15','0.20','0.30'][j],fontsize=11)
 for k,f in enumerate(['own','fixed']):
  for i,c in enumerate(names):
   r=next(r for r in pairs if r['level']==c and r['query']==f and r['tau']==['15','20','30'][j])
   n,a,b=map(int,[r['common'],r['up'],r['down']]);d=(a-b)/n
   # Paired image bootstrap using the three observed change categories.
   boot=np.random.default_rng(58000+100*j+20*k+i).multinomial(n,[a/n,b/n,1-(a+b)/n],10000)
   l,h=np.quantile((boot[:,0]-boot[:,1])/n,[.025,.975])
   ax.errorbar(d,10-i+.13-.26*k,xerr=[[d-l],[h-d]],fmt=['o','s'][k],ms=4,color=[teal,rust][k],capsize=2,label=['Condition own','Fixed clean'][k] if i==0 else None)
 ax.xaxis.set_major_formatter(PercentFormatter(1,1));ax.locator_params(axis='x',nbins=4)
axs[0].set_yticks(range(10,-1,-1),labels[1:]);fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.05))
fig.text(.12,.026,'Same-ID replay only. 10,000 paired image resamples per cell, nominal 95% intervals. Exploratory, unadjusted.',fontsize=9)
save('figure5-paired')
fig,axs=plt.subplots(1,3,figsize=(12,6),sharey=True);fig.subplots_adjust(top=.84,bottom=.19,wspace=.14)
fig.suptitle('05    Archived v1 rates by degradation and query',x=.12,ha='left',fontsize=15,weight='bold')
for j,ax in enumerate(axs):
 ax.set_title('Budget '+['0.15','0.20','0.30'][j])
 for k in range(2):
  x=[float(r[4+k].split(' / ')[j].strip('%')) for r in old['M6']]
  ax.scatter(x,np.arange(11,-1,-1)+.1-.2*k,color=[teal,rust][k],marker=['o','s'][k],label=['Condition own','Fixed clean'][k],s=21)
 ax.xaxis.set_major_formatter(PercentFormatter(100,1));ax.locator_params(axis='x',nbins=4)
axs[0].set_yticks(range(11,-1,-1),labels);fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.05))
fig.text(.12,.03,'Published aggregate points only. No historical pairings or paired intervals inferred.',fontsize=9)
save('figure5-v1')
print('PASS 4 SVG and PNG panels')
