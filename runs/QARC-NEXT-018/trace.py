"""Create the public experiment map from versioned files. No access to individual test artifacts."""
from pathlib import Path
import subprocess as sp,csv,hashlib
H=Path(__file__).resolve().parent
R=H.parents[1]
BASE='a3e48ec9b724f84646fbda701f68dfeeea71caeb'
def path(x):
    a,b=x.split('/',1)
    return 'runs/QARC-'+('LONG-001' if a=='L' else 'LONG-002' if a=='X' else 'NEXT-'+a)+'/'+b
items=[]
def row(id,section,claim,unit,evidence,code,config,method,kind='探索性'):
    parts=[[path(x) for x in col.split()] for col in (evidence,code,config)]
    items.append([id,section,kind,claim,unit,method,*[' | '.join(v) for v in parts],BASE])
row('E01','摘要 5.1 5.3 6.1 表1','冻结发生率、合格、全队列、分布、舍入复核','图像，一图一束一预算','007/evidence/table-main.csv 007/README.md 008/evidence/formal-handoff.json','006/next007_evaluate.py 004/common.py 003/diagnose.py 007/audit.py','007/approved.json 006/evidence/vit-parameters.json','前向匹配和逆向全子集枚举。只引用已发布聚合，批准提交 53eba7f8d914ffd8ac0fc81c353af9ffdb110d01','确认性单终点及附属描述')
row('E02','5.2 6.2 图2','分母逐键、小束、直接边、85格21组','图像或录音组乘条件','016/evidence/confusion.csv 016/evidence/audit.json 016/evidence/members.jsonl.gz 016/evidence/k2-search.jsonl.gz 016/evidence/graph-budget.csv','016/audit16.py 016/edges16.py 016/verify16.py','016/scope.md 016/inputs.json 010/visual-freeze.json L/PLAN.json','拓扑阈值与原边传播，端点反推另列')
row('E03','6.2','可编辑点限幅的历史错误','视觉条件记录','016/evidence/legacy.csv 016/evidence/legacy-switches.jsonl.gz','016/legacy16.py 003/diagnose.py','016/scope.md 016/inputs.json','同图同分同查询，改变释放盒')
row('E04','5.2 6.2 表2 讨论','三模型分母、共同支持、映射转移、跨预算唯一束','条件记录及跨预算唯一图像查询束','016/evidence/siglip.csv 016/evidence/siglip-paired.csv 016/evidence/confusion.csv 010/evidence/visual-paired.csv 011/evidence/unique-bundles.csv 010/evidence/visual-run-index.json','010/visual.py 003/diagnose.py L/science.py 016/analysis16.py 011/rebuild.py','010/visual-freeze.json L/PLAN.json 016/scope.md','偏序匹配、路径掩码、配对转移和逐束逻辑或')
row('E05','6.2','限幅与全域资格','四项束乘预算','016/followup/radius.csv 016/followup/radius.jsonl.gz','016/followup/radius.py 016/followup/public.py','016/followup/scope.md 010/secondary-freeze.json','双向传播与独立原边迭代')
row('E06','6.3','两至三路径、最短条数实例','视觉阳性记录','016/evidence/obstructions.jsonl.gz 016/evidence/positive-paths.jsonl.gz 016/evidence/forest.json','016/certificates16.py 016/contracts16.py 016/verify16.py','016/scope.md 016/inputs.json','端点集合相交与逐路径检查')
row('E07','6.3 附录C、D','反链解析、位移与证书残差','联合状态，非独立样本','010/evidence/anti4-summary.json 011/evidence/l1-certificate-audit.json 010/evidence/l1-cells.csv','010/secondary.py 003/repair.py 011/oracle.py 011/rebuild.py','010/secondary-freeze.json 010/audio-freeze.json','投影LP和全图LP，独立网格下界')
row('E08','1 图1 6.4 附录G 表6','第25格三对同子异父必要边','六个脱敏旧验证键','010/evidence/common-vit-l0.raw.jsonl.gz 016/evidence/axes.json 016/evidence/edges-by-axis.json 017/cases.json 016/followup/pair-witnesses.jsonl.gz 016/evidence/edge-switches.jsonl.gz','017/cases.py 016/followup/pairs.py 010/visual.py L/io_long.py','016/followup/scope.md 016/inputs.json 010/visual-freeze.json','归档键回接和逐边核对。案例取自第一版，标签源散列在 cases.json')
row('E09','6.4','路径触及、入边单删、比例删边和逐条森林','单删比较与原阳性分列','016/evidence/multi.csv 016/evidence/deletions.csv 016/evidence/edges.json 016/evidence/forest.jsonl.gz 010/evidence/ablation-cells.csv','016/edges16.py 016/contracts16.py 010/secondary.py','016/scope.md 010/secondary-freeze.json','最短路变化、兼容路径和原边核对')
row('E10','摘要 6.4 表3 图3','共享最优、逐格、确定对照、去重及补充轨','按图分组的条件记录','016/followup/forests.csv 016/followup/optima.csv 016/followup/pair-bounds.csv 016/followup/dedup.jsonl.gz 016/followup/factors.jsonl.gz 016/followup/parents.json','016/followup/global_forest.py 016/followup/pairs.py 016/followup/public.py','016/followup/scope.md 010/visual-freeze.json','消元、二元规划、分块穷举，路径生成共享')
row('E11','6.5','前四修复基线与前八反例','联合可行图与一条既有反例','008/evidence/repair-baseline-table.csv 005/evidence/replay-replay.json 005/evidence/replay-replay-subsets.jsonl.gz','008/analysis.py 003/repair.py 005/replay.py 007B/solve.py','008/protocol.json 005/protocol.json 007B/protocol.json','匹配与两种次序对照，反例全枚举')
row('E12','6.5 表4','两合同、基线、可行数及撤空','225个事件和另列的378对，非相加','008/evidence/m5-table.csv 016/evidence/contracts.csv 016/evidence/contracts.jsonl.gz','008/withdrawal.py 008/analysis.py 010/withdraw_fit.py 016/contracts16.py','008/protocol.json 010/m5-freeze.json 016/scope.md','角色枚举，按图配对，扩展用反向原边核对')
row('E13','6.5','共同掩码空，停止补标','图像与共同标签单元','013/evidence/verification.json 014/evidence/decomposition.json 015/evidence/result.json 015/evidence/independent.json','013/verify_public.py 014/audit_masks.py 015/coverage_gate.py 015/verify_screen.py','014/PLAN.json 015/PLAN.json','共同标签交集，性能不可估')
row('E14','6.5 表5','压缩与受控扰动异向','COCO图像配对','008/evidence/m6-table.csv 008/evidence/m6-summary.json 010/evidence/m6-controlled.csv','008/m6_score.py 008/analysis.py 010/m6.py 004/common.py','008/protocol.json 010/secondary-freeze.json 007B/protocol.json','匹配、同图两臂共同D、配对重采样')
row('E15','5.2 6.5','录音组与雨声依赖','录音组及跨预算去重事件','010/evidence/audio-cells.csv L/evidence/audio-conditions.csv 013/evidence/verification.json 013/README.md','010/audio_score.py L/science.py 013/verify_public.py','010/audio-freeze.json L/PLAN.json','AST原图和图变体，掩码与原边复核')
row('E16','5.3 讨论','位序风险及还原','原始掩码记录','013/evidence/query-order.json 013/evidence/verification.json 016/evidence/audit.json','013/reconstruct.py 013/verify_public.py 016/audit16.py','L/PLAN.json 016/inputs.json','先按原顺序解码，不能把升序数组直接套位图')
row('E17','摘要 4.4 6.4 附录F 图4','原边最小损失及互斥父集','原阳性条件记录','018/evidence/common.json 018/evidence/common-cuts.jsonl.gz 018/evidence/common-pairs.json 018/evidence/cell25.json 018/evidence/cell25-cuts.jsonl.gz 018/evidence/cell25-pairs.json 018/evidence/old601.json 018/evidence/old601-cuts.jsonl.gz 018/evidence/old601-pairs.json 018/local.log','018/inputs.py 018/solve.py 018/verify.py 018/pairs.py','018/scope.md 016/inputs.json 010/evidence/visual-run-index.json','原边传播、分块、无分块分支剪枝、配对短证书')
row('E18','6.3','必须三路径的完整判别','17记录15图像','018/evidence/three.json 018/evidence/conflicts.jsonl.gz 018/comparison.log','018/certify.py 018/verify.py 018/compare.py','018/scope.md 013/evidence/query-order.zip','原边逐源搜索和反向闭包，提交后才比对历史键')
row('E19','6.6 图5','分折、删边、拟合和随机束','图像或录音组','X/A/summary.json X/A/paired.csv X/A/seeds.csv X/A/shards.zip X/A/audit.json','X/A/run.py X/A/engine.py X/A/statistics_a.py X/A/plots.py X/A/audit.py','X/A/PLAN.json','改变输入随机流，单位聚类及Holm')
row('E20','6.4 6.7 图6','松弛陷阱、重优化与留出','图像','X/B/splits.csv X/B/cluster-summary.csv X/B/paired.csv X/B/evidence/tightened.json','X/B/study.py X/B/tighten.py X/B/independent.py X/B/report.py','X/B/PLAN.json X/B/stats-plan.json','独立分离，聚类重优化使用历史表')
row('E21','摘要 表A 5.2 6.8 图7','WordNet 结构相容','1000释义组','X/C/audit.json X/C/summary.csv X/C/samples.jsonl.gz X/C/paths.jsonl.gz X/C/provenance.json X/C/graph.json','X/C/prepare.py X/C/train.py X/C/evaluate.py X/C/verify.py X/C/figures.py','X/C/PLAN.json X/C/sources.json','质心、五初值、原边和路径')
row('E22','6.6','像素扰动','3998图像','X/D/pixel.csv X/D/gpu01.log X/D/analysis.log','X/D/pixel.py X/D/analyze.py 010/m6.py','X/D/PLAN.json 007B/protocol.json','整图重抽，同图十次')
row('E23','6.9 图8','预算与分数敏感性','旧两队列','X/D/grid.csv X/D/grid.zip X/D/stress.csv','X/D/sweep.py X/D/analyze.py','X/D/grid-plan.json X/D/PLAN.json','固定四项与组合干预')
row('E24','4.2 6.9 图9','双端筛查与计时','旧查询与独立生成图分列','X/D/real.csv.gz X/D/real.log X/D/scale.csv X/D/speed02.log','X/D/real.py X/D/speed.py X/D/analyze.py','X/D/speed.py X/D/grid-plan.json','交替计时和三路复核')
row('E25','6.5','强基线、撤回与缺失','旧601及COCO','X/F/old-summary.json X/F/coco-summary.json X/F/old-decisions.jsonl.gz X/F/coco-decisions.jsonl.gz X/F/old-withdraw.jsonl.gz X/F/coco-withdraw.jsonl.gz','X/F/compare.py X/F/verify.py','X/F/PLAN.json 008/protocol.json','逐样本合法性和24顺序')
files=sorted({f for r in items for col in r[6:9] for f in col.split(' | ')})
def git(*args):return sp.check_output(['git',*args],cwd=R).decode().strip()
def objects(ref):
    return {line.split('\t')[1]:line.split()[2] for line in git('ls-tree','-r',ref,'--',*files).splitlines()}
base=objects(BASE)
assert set(files)==set(base),set(files)-set(base)
assert objects('HEAD')==base
assert not git('status','--porcelain','--',*files)
for r in items:
    f=r[6].split(' | ')[0]
    r.extend([git('log','-1','--format=%H',BASE,'--',f),'https://github.com/lym2128094758/QARC-MAKE-Research/blob/'+BASE+'/'+f])
def save(n,rows):
    with (H/n).open('w',encoding='utf8',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
save('claim-evidence.csv',[['id','正文','属性','主张','单位','实现及范围','证据','代码','配置','一致快照提交','首项证据最后修改提交','首项固定链接']]+items)
save('source-blobs.csv',[['path','git_blob','commit']]+[[f,base[f],BASE] for f in files])
print('claims',len(items),'versioned paths',len(files),'baseline',BASE)
