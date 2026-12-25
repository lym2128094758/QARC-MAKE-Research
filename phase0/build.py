from pathlib import Path
import json, math
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from statistics import NormalDist
import os
os.chdir(Path(__file__).resolve().parent)
s=Path('Experiments-Tables.md').read_text(encoding='utf8')
risk=Path('Revision-Risk-Audit-zh.md').read_text(encoding='utf8')
def rows(i):
    return [[v.strip() for v in l.strip('|').split('|')] for l in s.split('## Table '+str(i)+' —')[1].split('###')[0].split('## ')[0].splitlines() if l.startswith('|')][2:]
def ci(k,n):
    z=NormalDist().inv_cdf(.975)
    m=(k+z*z/2)/(n+z*z)
    r=z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return 100*k/n,100*(m-r),100*(m+r)
def fmt(k,n):
    return '%.1f%% [%.1f%%, %.1f%%]'%ci(k,n)
def vals(s):return [float(t.strip('%')) for t in s.split(' / ')]
a,b,c=rows(1),rows(3),rows(4)
assert (len(a),len(b),len(c))==(6,3,12)
assert '126/188' in risk and '1,780 + 2,770 + 2,997 + 3,000 = 10,547' in risk
assert '3 / 0 / 0 / 10,544' in s and 'Mismatch count | 0' in s
report="""# QARC / Phase 0 · v1 历史表格校订稿

依据 Deep-FlowQuiet/CASM 的 paper-MAKE-E-L0 下两份同名 Markdown 快照。用 Python 3、numpy 和 matplotlib 执行 python build.py 可重建图表。历史汇总未经逐图复验，禁止填入 v2。图 3 按整数计数复算，图 4、5 使用已舍入的汇总值。M6 连线只比较同一条件的两个汇总率，不能据此做配对检验。

## 表 2a · anti4 对照（ViT-B/32）

按上游交接，每张图取一个 anti4 查询束并测四档预算，共 12,000 次候选评估。历史回执中的 anti4 等式检查累计 10,547 次，失配 0 次，结构正例 3 次、负例 10,544 次。代码要求联合及所有单项 L1 优化值有限。逐预算 anti4 有限次数须从原始 stats.anti4 核对，风险审查所列的逐预算数字与 top-4 L0 分母相同。L1 证书另走逐事件校验。

## 表 2b · top-4 正例（ViT-B/32）

|预算|L0 正例事件|反链正例事件|反链占比及 Wilson 95% 区间|
|---|---:|---:|---|
"""
rates=[]
for i,(model,t,counts,old,anti,_) in enumerate(a):
    k,n=map(int,counts.replace(',','').split('/'))
    h,total=map(int,anti.split(' =')[0].split('/'))
    assert k==total and round(100*k/n,2)==float(old.split('%')[0])
    rates.append(ci(k,n))
    if i<3:report+=f'|{t}|{k}|{h}|{fmt(h,k)}|\n'
assert sum(int(x[2].split('/')[0]) for x in a[:3])==240
assert sum(int(x[4].split('/')[0]) for x in a[:3])==162
report+=f"""
跨预算共 240 次正例事件，含 162 次反链正例事件。按图像与查询束去重后，反链占比为 126/188 = {fmt(126,188)}。去重数沿用风险审查记录，缺少逐束键，尚未独立验证。各预算的唯一束数待核。区间使用标准正态 0.975 分位数，无连续性校正。

## 表 3 · M5 旧版撤回比较

|预算|平均撤回数|束覆盖率|F1|mAP|
|---|---|---|---|---|
"""
for t,w,p,cov,f,m in b: report+=f'|{t}|{w}|{cov}|{f}|{m}|\n'
report+="""
撤回数、覆盖率按原方法、低分优先、随机排列。F1 和 mAP 首列为干净输入，其余顺序相同。覆盖率反映可评估范围。

## 交接与下一步

1. 请原作者提供可访问的数据路径或脱敏文件清单。需要 scores601_crossfit_1000.npz、scores601_rn50_crossfit_1020.npz、m6_jpeg_crossfit.npz、m6_noise_blur_crossfit.npz 或等价分片，以及 bbox_labels_600_hierarchy.json、图像 ID、类别 MID 顺序、五折划分及校准参数、逐事件结果和 L1 证书。核对文件实际样本量及是否为冻结版本。原图和模型权重留在数据盘。
2. 优先用同一批图像、固定查询和预算对照旧版与修正版。覆盖全部分母，记录可行性、最少修改数、事件翻转、并列修改集及无解状态。M4/M5 分开比较两种撤回定义，M6 分别核对退化后重新选取与固定干净查询。L1 数值不确定单列。
3. 对照完成前只把这些图作为历史预览。A 层 5% 不用作判定依据。另需核验参考文献、锁定第二数据集、模型权重、主参数、统计单位、撤回定义和并列解处理，再启动 v2。

## 附录 · 探索性剩余 Precision（同三种策略，历史区间）

"""
for t,w,p,*_ in b: report+=f'- τ={t}　{p}\n'
Path('Phase0.md').write_text(report,encoding='utf8')
Path('historical_tables.json').write_text(json.dumps(dict(source='v1 markdown aggregates only',L0=a,M5=b,M6=c),indent=2),encoding='utf8')
colors=['#00796b','#b84e22','#355fa0']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdcad4','font.size':11})
pdf=PdfPages('Figures.pdf')
def finish(fig,title):
    fig.suptitle(title,x=.17,ha='left',fontsize=17,weight='bold',color='#132f49')
    fig.text(.17,.035,'V1   /   HISTORICAL AGGREGATES     •     Pending image-level review     •     Excluded from v2',fontsize=9,color='#52657a')
    fig.subplots_adjust(left=.17,bottom=.18,top=.81,right=.96,wspace=.38)
    for ax in fig.axes:ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    pdf.savefig(fig);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,6))
for i,(v,l,u) in enumerate(rates):
    ax.errorbar(v,5-i,xerr=[[v-l],[u-v]],fmt='o',capsize=5,color=colors[i//3])
    ax.text(u+.14,5-i,f'{v:.2f}%  [{l:.2f}, {u:.2f}]',va='center',fontsize=10)
ax.set_yticks(range(5,-1,-1),[x[0][5:]+'   '+x[1] for x in a]);ax.set(xlim=(0,9),ylim=(-.6,5.6),xlabel='Hidden exposure rate (%)   /   Wilson 95% intervals')
finish(fig,'03    L0 exposure by backbone and budget')
fig,axs=plt.subplots(1,2,figsize=(10,6))
for ax,j,label in zip(axs,[1,3],['Mean withdrawals','Bundle coverage (%)']):
    for i,name in enumerate(['Original','Low score','Random']):
        ax.plot([r[0] for r in b],[vals(r[j])[i] for r in b],marker='o',label=name,color=colors[i])
    ax.set(xlabel='Budget',title=label)
axs[0].legend(frameon=False,loc='center right')
finish(fig,'04    M5 withdrawal and coverage   /   ViT-B/32')
fig,axs=plt.subplots(1,3,figsize=(11,7),sharey=True)
for i,ax in enumerate(axs):
    for j,r in enumerate(c):
        x,y=[vals(v)[i] for v in r[-2:]]
        ax.plot([x,y],[j,j],color='#99aabb');ax.scatter(x,j,color=colors[0],s=55);ax.scatter(y,j,marker='x',color=colors[1],s=32)
    ax.set(title='Budget '+a[i][1],xlabel='Exposure (%)',xlim=(0,[13,9,3][i]))
axs[0].set_yticks(range(len(c)),[r[0] for r in c]);axs[0].invert_yaxis()
fig.text(.17,.895,'Green dot = condition-specific top-4       Orange cross = fixed clean top-4       /       Scales vary by panel')
finish(fig,'05    M6 query selection under degradation   /   ViT-B/32')
pdf.close()
