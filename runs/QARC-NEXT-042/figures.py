"""Render historical statistics only, independent from either manuscript."""
from pathlib import Path
import csv,json,math,numpy as np,sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
H=Path(__file__).resolve().parent;R=H.parent
def read(s):return list(csv.DictReader((R/('QARC-NEXT-'+s)).open(encoding='utf8')))
def wil(k,n):
 z=1.959963984540054;p=k/n;c=(p+z*z/(2*n))/(1+z*z/n);h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
 return (c-h,c+h)
def build():
 v=read('010/evidence/visual-cells.csv');a=[x for x in read('034/actions.csv') if x['truth']=='historical'];b=[x for x in read('008/evidence/m6-table.csv') if int(x['quality'])]
 for x in v:
  k,n=int(x['K']),int(x['D']);assert abs(k/n-float(x['K_D']))<1e-12
  assert np.allclose(wil(k,n),[float(x['K_D_lo']),float(x['K_D_hi'])],rtol=0,atol=1e-12)
 assert len(v)==128 and len(a)==50 and len(b)==6
 (H/'visual.json').write_text(json.dumps([v,a,b],indent=1),encoding='utf8')
def save(fig,i):
 fig.savefig(H/f'fig{i}.svg',metadata={'Date':None})
 fig.savefig(H/f'fig{i}.png',dpi=150);plt.close(fig)
def style(ax):
 ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',color='#dee7e7',lw=.7);ax.set_axisbelow(True)
if __name__=='__main__':
 if '--rebuild' in sys.argv:build()
 v,a,b=json.loads((H/'visual.json').read_bytes())
 mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,'svg.fonttype':'none','svg.hashsalt':'qarc42','axes.titlelocation':'left','text.color':'#18313f'})
 pal=['#00685f','#b85721','#315698','#97752a','#685081']
 fig,axes=plt.subplots(1,2,figsize=(17,17));fig.subplots_adjust(left=.202,right=.96,top=.927,bottom=.065,wspace=.90)
 for ax,part in zip(axes,[v[:64],v[64:]]):
  lab=[]
  for j,x in enumerate(part):
   f=x['family'].replace('shared_','s.').replace('antichain','anti').replace('threshold','thr');m=x['model'].replace('oidv2','R101')
   lab.append(f"{x['dataset']}  {m}  {f} {x['k']}  {x['tau']}     {x['K']}/{x['D']}")
   p,l,h=[100*float(x[n]) for n in ['K_D','K_D_lo','K_D_hi']]
   c=pal[['old601','common','coco'].index(x['dataset'])]
   ax.plot([l,h],[j,j],color=c,lw=1.3);ax.scatter([p],[j],s=12,color=c)
  ax.set_yticks(range(len(part)),lab,fontsize=8.7);ax.set_ylim(63.7,-.7);ax.set_xlim(-.2,100*max(float(x['K_D_hi']) for x in part)*1.04);ax.set_xlabel('合格图中的联合超限率（%）');style(ax)
  ax.set_title('图轴　模型　查询族 k　半径　告警数 / 合格数',fontsize=11,pad=10,loc='right')
 fig.text(.032,.97,'图 3　历史视觉队列的 128 个条件',fontsize=19,weight='bold')
 fig.text(.032,.953,'点为告警率，横线为 Wilson 95% 参考区间。分母按各自条件确定。左右图按各自范围标尺，不能跨格累加样本。',fontsize=11)
 fig.text(.032,.016,'old601 与 common 共用 Open Images 旧图，coco 为 COCO-Stuff。s. 表示共享关系，anti 表示反链，thr 表示阈值查询。',fontsize=10);save(fig,3)
 fig,axes=plt.subplots(1,3,figsize=(14,6.8));fig.subplots_adjust(left=.164,right=.98,top=.78,bottom=.20,wspace=.21)
 groups=sorted({r['group'] for r in a});names=['最少撤回','最大违规','最低置信','历史随机 50 次','均匀 24 排列']
 for ax,col,title in zip(axes,['withdraw','coverage','empty'],['平均撤回数（项）','原始四位置覆盖率（%）','空输出比例（%）']):
  style(ax)
  for j,method in enumerate(['exact','violation','lowest','random50','uniform24']):
   sel=sorted([x for x in a if x['method']==method],key=lambda d:d['group']);ax.scatter([float(x[col])*(1 if col=='withdraw' else 100) for x in sel],np.arange(10)+.14*(j-2),s=22,color=pal[j],label=names[j])
  ax.set_xlim(-.04,4.1 if col=='withdraw' else 102);ax.set_yticks(range(10),[g+'   n='+next(x['N'] for x in a if x['group']==g) for g in groups] if col=='withdraw' else []);ax.set_ylim(9.65,-.65);ax.set_title(title,pad=10)
 fig.text(.035,.92,'图 4　撤回数量、展示覆盖与空输出',fontsize=17,weight='bold')
 fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,frameon=False,bbox_to_anchor=(.035,.825),loc='lower left')
 fig.text(.035,.085,'每行给出数据轴、模型、可编辑项数和图数。随机结果先在图内平均。点为已观察有限样本的描述值，不附总体置信区间。')
 fig.text(.035,.042,'所有策略共同保留的位置为空，原 F1 与宏 mAP 均为 NA。覆盖和预测质量分别报告。');save(fig,4)
 fig,ax=plt.subplots(figsize=(10,5));fig.subplots_adjust(left=.27,right=.94,top=.76,bottom=.26);style(ax)
 ax.axvline(0,color='#8e999e',ls='--');labels=[]
 for i,x in enumerate(b):
  v,l,h=[100*float(x[k]) for k in ['common_D_delta','ci_low','ci_high']];c=pal[i%2]
  ax.plot([l,h],[i,i],lw=2,color=c);ax.scatter(v,i,s=38,color=c);labels.append('Q'+x['quality']+'    '+['固定查询','重新选择'][i%2]+'    n='+x['common_D'])
 ax.set_yticks(range(6),labels);ax.set_ylim(5.65,-.65);ax.set_xlabel('压缩后减干净基线（百分点）');fig.text(.055,.89,'图 5　COCO-Stuff 真实 JPEG 压缩的配对变化',fontsize=16,weight='bold')
 fig.text(.055,.12,'每行分母为两种输入都合格的图像数。点为条件告警率之差，横线为按图配对重抽 2,000 次的 95% 区间。')
 fig.text(.055,.06,'基线共 3,998 张图。各压缩条件为探索性对照，未校正多重比较。');save(fig,5)
