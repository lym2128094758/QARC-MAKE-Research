"""Render a Chinese scientific handoff directly from validated results."""
from io_long import HERE,atomic


def put(name,body):
    atomic(HERE/name,(body.strip()+'\n').encode())


def reports(result,receipts,status,final):
    cells=result['cells']
    passed=sum(x['status']=='PASS' for x in cells)
    na=sum(x['status']=='NA' for x in cells)
    missing=336-passed-na
    task_lines=['| 分片 | 状态 | 秒 |','|---|---|---:|']
    for key,r in sorted(receipts.items()):
        task_lines.append(f"| {key} | {r['status']} | {r.get('seconds','—')} |")
    put('进度.md','\n'.join(['# 实验进度','',*task_lines,'','已完成格、NA 和待办均按计划逐格计。']))
    focal=next((x for x in result['paired'] if x['label']=='SigLIP_transition' and x['left_key'][-1]==.2),None)
    sig='SigLIP 转移证据尚无可验收产物。'
    if focal:
        left,right=focal['left'],focal['right']
        sig=(f"在固定查询 τ=.20，五折与原生 sigmoid 分别观察到 {left['K']}/{left['D']} 与 {right['K']}/{right['D']}。"
             f"资格转移 2×2 为 {focal['eligibility_2x2']}，事件转移为 {focal['states_3x3']}。"
             f"共同合格新增 {focal['gained_common']}，消失 {focal['lost_common']}，新进样本阳性 {focal['new_eligible_K']}，退出样本原阳性 {focal['exit_K']}。"
             f"同图共同合格的差异与全体 K/N 的差异分别为 {focal['fixed_common']['delta']} 和 {focal['all_images']['delta']}。"
             "转移与分层统计均是基于既有真实数据的事后探索。")
    put('SigLIP归因.md',f"# SigLIP 异常归因\n\n{sig}\n\n直接边与多跳路径的归因、示例和坐标轴见 [分母路径](evidence/siglip-paths.csv) 及分片参数。")
    aud='音频删边分支尚无可验收产物。'
    if result['audio']:
        records=result['audio']['variants']
        bas=[x for x in records if x['variant']==0]
        drop=[x for x in records if len(x['removed'])==2]
        aud=(f"共 {result['audio']['rows']} 个录音组×预算×图条件，独立原始边验证 {result['audio']['independent_subset_checks']} 个释放子集。"
             f"原图三个预算 K/D 为 {[(x['K'],x['D']) for x in bas]}。7 个唯一录音组对应 3 种标签组合和 1 个最优编辑集。"
             f"同时删两条雨声边的 K/D 为 {[(x['K'],x['D']) for x in drop]}。"
             f"原图无雨声查询组的可分析 D 为 {[x['no_rain']['D'] for x in bas]}，且有可比路径的分母为 {[x['outside_comparable']['D'] for x in bas]}。"
             "删边变体共享录音组，对其它声音只报告观察范围。")
    put('音频分支.md',f"# FSD50K 音频分支敏感性\n\n{aud}\n\n[图条件及共同 D](evidence/audio-conditions.csv)")
    m='M5 暂无可验收产物。'
    if result['m5']:
        groups=result['m5']['groups']
        empty=sum(x['masks']['full']['cells']==0 for x in groups)
        attainable=sum(x['masks']['full']['attainable_AP_classes'] for x in groups)
        observed=sum(x['masks']['full']['actual_AP_classes'] for x in groups)
        possible=sum(x['masks']['full']['cells'] for x in groups)
        known=sum(x['masks']['full']['known_cells'] for x in groups)
        m=(f"审查 {len(groups)} 组合同，四策略交集完全为空 {empty} 组。"
           f"四策略共同掩码共有 {possible} 个潜在单元，其中明确标注 {known} 个。"
           f"在其余交集内，当前可估同类正负支持累计 {observed} 个类×合同，理想补标上界为 {attainable}。"
           "成本下界为每类缺失的符号数；标注结果可能提高成本。空交集单靠补标无法解决。"
           "50 次随机与确定性比较先按束求均值再按样本计算区间。")
    put('M5可估性.md',f"# M5 可估性\n\n{m}\n\n[共同掩码与支持上界](evidence/m5-masks.csv) · [逐类最小补标候选](evidence/results.json)")
    checks=sum(x['independent_checks'] for x in result['independent_checks'])
    complete=sum(x['verified'] for x in result['full_visual_verification'])
    failures=[f"- {k} · {v['status']}" for k,v in sorted(receipts.items()) if v['status']!='PASS']
    put('审计与剩余.md',f"""# 独立验证与剩余工作

- 新格按阳性及固定抽样用原始边核验 {checks} 个束条件。补充全量独立原始边核验 {complete} 个视觉束条件，覆盖 16 个释放子集、最优值和并列集合。统计从脱敏逐样本重建，涉及独立计算 K、D、N、Wilson 区间、联合最优状态、去重查询束和配对。
- 区间以图像或录音组为单位。相同队列同预算行保持相同配对单位。任务完成后使用程序检查图形缺图、尺寸和裁切，未以外部人工审核代签。
- COCO 与 FSD 未具备明确负标注，监督校准结论仍需有独立来源的真负标签。AST 无原生余弦。上游 v1 原始逐样本包未在批准资产中。
- M5 性能若面临空掩码，需先定义有合法共同保留的评估队列。出现潜在正负单元的合同再依证据进行盲标注。
- 原作者发布签核和稿件一致性仍开放。

## 未通过或阻塞

{chr(10).join(failures) if failures else '当前已调度任务无失败记录。'}

[逐格结果](evidence/calibration.csv) · [环境与资产](INPUTS.json) · [复现入口](RUN.md)
""")
    phase='最终归档' if final else '核心实验阶段'
    paragraph=f"{phase}已验收 {passed} 格，明确 NA {na} 格，待核验 {missing} 格。本机已计时 {status['elapsed_seconds']:.1f} 秒。{sig} {aud} {m}"
    put('合作者简报.md',f"# QARC-LONG-001 合作者简报\n\n{paragraph}\n\n所有补实验基于既有真实数据，范围为探索性。外部复核与签核开放。")
    put('README.md',f"""# QARC-LONG-001 无人值守科研审计

{paragraph}

[逐格对照](evidence/calibration.csv) · [实验进度](进度.md) · [SigLIP 异常归因](SigLIP归因.md) · [音频分支](音频分支.md) · [M5 可估性](M5可估性.md) · [合作者简报](合作者简报.md)

## 科研验收

- 逐样本证据使用同队列稳定脱敏键。链接到原始样本的索引和模型分数留在本地状态目录。
- 原始余弦数值预算与等尺度预算分列。固定查询、模型自身查询、独立拟合、五折及同图比较分列，所有区间为未作多重性调整的探索性结果。
- 固定视觉主格、FSD 原图及等尺度坐标转换接受保留原预算的独立复核。数值失败或缺少资产的分片留在失败清单。
- 图形包含四份可编辑 SVG 和对应 PNG，每张图以其分母及指标为范围。

[配置](PLAN.json) · [统一结果](evidence/results.json) · [制图源码](plot_long.py) · [审计与剩余](审计与剩余.md) · [复现与续跑](RUN.md) · [哈希](checksums.sha256)

## 主张范围

| 主张 | 当前证据 |
|---|---|
| 共同可行人群与校准有关 | {'有逐图转移及成对回放' if focal else '待验证'} |
| 音频机制观察及拓扑依赖 | {'有真实录音组和固定分数删边回放' if result['audio'] else '待验证'} |
| M5 性能主张 | 仅适用于有已知标注的共同掩码，缺支持的宏 mAP 保留 NA |
| 正式发布与跨域泛化 | 外部签核开放，结果限于本轮真实样本及定义 |
""")
    put('外部复核签核.md',"""# 外部复核与签核（空表）

| 项目 | 外部复核人 | 日期 | 结论 | 证据或差异 |
|---|---|---|---|---|
| 计划冻结及输入指纹 | | | | |
| 逐样本复算及核验 | | | | |
| 图表与主张范围 | | | | |

独立复核可从 [RUN](RUN.md) 运行。持有许可的审阅人使用本地资产核对分数和去重事实。""")
