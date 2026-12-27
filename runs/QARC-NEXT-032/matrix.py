from pathlib import Path
import csv,collections,json,sys
H=Path(__file__).resolve().parent;R=H.parents[1]
data="""0|总纲6.0.1 风险3|拆分反链控制等式|v1汇总表分离|3000束四预算中可行10547，结构阳性3|phase0/historical_tables.json|只核对归档计数，缺原逐束输入|PARTIAL|C 原始证书|038
0|总纲6.0.1–2 风险4|反链事件与唯一束及Wilson|v1原表|240事件、188唯一束、126唯一反链束|phase0/Experiments-Tables.md|复算126/188|PASS|历史汇总限定|032
0|总纲6.0.3 风险5|Precision次要与覆盖|四项有标注图分层|61张完整旧图中未覆盖原134条告警|runs/QARC-LONG-002/F/11_强基线对比报告.md|核过共同支持缺口|PASS|不能推断准确率|034
0|总纲6.0.4|A层5%阈值|不用于新增判定|未用于本轮研究|phase0/Phase0.md|不改原稿|NOT_APPLICABLE|排除写稿事务|042
0|总纲6.0.5|旧版三类图|汇总重绘|M6缺逐图配对|phase0/Figures.pdf|未取得原JSON|PARTIAL|C 历史结果文件|038
0|总纲6.0.6–7|参考资料与原稿同步|限研究证据|暂停|AGENTS.md|明确排除|NOT_APPLICABLE|本轮禁止改稿|042
0|风险3 总纲1.1|恢复历史标签与分层|A0字节前缀和原脚本|41620候选，三表逐字节命中|038/prefix.json|四个SHA复核|PASS|末行截断，不得当完整真值|038
0|总纲1.1|冻结图像与分数|原ID取回不替补|3000同ID，2825同字节|038/scan.csv|A0对比|BLOCKED|C 缺175原字节及历史分数、下载表|038
1|总纲5 计划6|事先固定主终点、预算、样本|批准的独立拟合1000及官方测试3000|主设置118/2751|030/00_最终科研总报告.md|仅公开汇总重算区间|PASS|冻结不复开|032
1|总纲6.1.1 计划3|不同视觉语言骨干|ViT-B/32及SigLIP|共同轴3000图，五折|039/summary.csv|前向、反向区间传播|PASS|原生尺度不可直接排序|039
1|总纲6.1.3 计划3|独立监督多标签检查点|OIDv2 ResNet101|545节点固定查询3/2431|039/summary.csv|核对分数摘要、合格人数|PASS|预训练重叠未证排除|039
1|计划3|五折映射与重建|训练折干净分数，折外评估|5×600，四套模型|010/evidence/visual-run-index.json|沿用原折号和独立拟合统计|PASS|条件于给定折|039
1|计划3|原生、仿射、全局、温度及Platt|4模型折外，显式正负|23个模型映射组合|039/parameters.json|正反原边一致|PASS|仅观测标签，非总体校准|039
1|计划4 总纲6.1.2|top1/2/4/8，预定4主档|三图八模型轴|扩展至16/32，485892条件|040/cells.csv|重算成本和预算|PASS|事后扩展不替正式队列|040
1|计划4|阈值、反链、随机、共享祖先与后代|真实层级旧矩阵|128视觉格含113候选，445876评估|010/evidence/visual-cells.csv|逐族核实与NEXT016复核|PASS|空查询分列|032
1|计划4|可选顺序自适应查询|不纳入主档|未运行|032/protocol.json|无|NOT_RUN|可选非主线，需新协议|042
1|计划5.1|局部贪心与置信顺序|同权限同图真实前四|6998图，贪心和精确逐图打平|runs/QARC-LONG-002/F/verify.py|重新执行两图合法性检查|PASS|八项有反例|040
1|计划5.1|一致性投影与LP最优|相同约束下投影，独立LP复核|共同图153修复，36格L1|010/evidence/repair-common.raw.jsonl.gz|抽核全图与压缩LP|PASS|不称复现外部handoff|032
1|计划5.2|最小、最低、最大违规、随机50|严格与可改一项分列|756合同，37800随机输出|032/second.json|按标签身份重建全部动作|PASS|随机数不扩充图数|034
1|计划5.2|可选监督一致性上界|未把单向闭包充当训练模型|未运行|runs/QARC-LONG-002/F/11_强基线对比报告.md|动作空间不同|NOT_APPLICABLE|不在等权限比较内|042
1|计划6 总纲7|主率、Wilson及四类统计单位|按格区分图、束、预算和事件|正式4.29%，探索另列|011/A4-claim-evidence.csv|复算正式区间和旧格计数|PASS|跨格不汇为独立图|041
1|计划6|反链解析及结构拆分|真实四项对照|8700补充，7292适用，差异0|010/evidence/anti4-summary.json|检查适用数及差异|PASS|与事件占比分开|032
1|计划6 总纲7|L1阈值、对偶界与残差|36视觉格和6音频格|视觉最大残差2.78e-17，最大gap 0，最小下界0|010/evidence/l1-cells.csv|复算列极值和未决数|PASS|同联合求解在两个阈值重复|041
1|计划6|撤回均数与覆盖|4位置固定分母|10组，18144个排列结果|034/actions.csv|与031和可行掩码交叉核对|PASS|仅动作|034
1|计划6 总纲7|全策略共同保留F1及宏mAP|3确定策略和50次随机交集|756条交集均空|032/second.json|逐行集合求交|BLOCKED|F 补全真值也不可估|034
1|计划6 风险5|撤回后预测及真实标签支持|显式标签上保留预测单列|38位置找到5个直接证据|033/updates.json|复核导入与区间|PARTIAL|B 30项盲标，独立标注和裁决|033
1|计划7|Figure 3 按图轴模型查询的率与Wilson|归档统计生成|128个视觉条件|042/fig3.svg|程序重算每行|PASS|探索性|042
1|计划7|Figure 4 撤回质量与覆盖|10组5策略|覆盖和空输出可画，原F1及mAP为NA|042/fig4.svg|不绘虚假质量值|PARTIAL|F 原估计量不可定义|042
1|计划7|Figure 5 真实退化两轨配对|COCO真实JPEG|固定与重选，三质量|042/fig5.svg|由配对结果生成|PASS|探索性未校正|042
2|总纲6.2.1–2 计划2|第二真实层级及体检|COCO、音频、释义分别登记|FSD 36节点27边，独立SONYC 22节点15边|037/cohort.json|复核分组去重，类别人工覆盖|PARTIAL|G 第二音频本体仅首分片，跨本体语义重合不确定|037
2|总纲6.2.3 计划6|JPEG编码器、色度、质量与两种查询|COCO 3998图 Q20/50/90|实际重新编码，两轨配对|008/evidence/m6-table.csv|重读轨道与区间|PASS|无跨平台外推|042
2|总纲6.2.3 计划6|噪声及模糊|COCO 7996个变体|主档固定查询效应均为负|010/evidence/m6-controlled.csv|按轨核对|PASS|未校正，非对抗攻击|032
2|总纲6.2.4|随机删边10%及20%|共同图30个种子|SigLIP两成删边9次全队列率上升|runs/QARC-LONG-002/A/05_多随机种子实验报告.md|分开资格和阳性变化|PASS|受分母影响|039
2|总纲6.2.4|子图LP等价与耗时|保持无锚点分量|每视觉格16例全图对照|010/evidence/l1-cells.csv|检查计时、残差|PASS|有限样例|041
2|总纲6.2.5|真实非图像任务|AST和PANNs，另训城市声音模型|219组，新增259录音9验证传感器|036/conditions.csv|独立传播和岭回归|PASS|观察到局部机制，不主张泛化|036–037
2|总纲6.2.6|独立输出，不覆盖旧证据|单独研究分支|仅新增任务和根记录|032/sources.csv|git diff原基线|PASS|不合并主分支|042
3|计划8 A0/A3|快照与逐项抽核|固定输入和独立统计|1055字段、19053音频条件|032/replay-check.json|重建原始动作与身份|PASS|仅限列明输入|041
3|计划8 A4|结论与证据对应|原矩阵加本矩阵|原结论25项，分开负结果|030/02_论文主张与证据矩阵.csv|检查证据位置|PASS|非投稿授权|042
3|计划8 A5|干净工作树跨环境复现|独立Python及依赖|主核验命令见回执|041/receipt.json|跨环境，无外部独立人员|PASS|外部签核另列|041
3|计划8 A6|外部确认及独立签核|保留空表|无人签核|041/signoff.csv|不代签|BLOCKED|E 需独立人员与设备|041
3|计划8|稿件一致性与投稿|暂停|无|AGENTS.md|本轮排除|NOT_APPLICABLE|按负责人要求|042"""
out=[]
for x in data.splitlines():
 phase,src,req,method,size,path,review,status,gap,task=x.split('|')
 if path[:3].isdigit():path='runs/QARC-NEXT-'+path
 exists=(R/path).is_file()
 if not exists or (path.endswith('receipt.json') and not json.loads((R/path).read_bytes()).get('passed')):
  status='NOT_RUN';review='等待生成可核实证据'
 out.append([phase,req,src,'否' if '可选' in req or status=='NOT_APPLICABLE' else '是',method,size,path,review,status,gap,'是' if status in ['PARTIAL','BLOCKED','FAILED'] else '否',task])
with (H/'mainline-acceptance.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('Phase 原始要求 来源章节 必做 方法与配置 实际规模及结果 证据 复核 状态 缺口与限制 影响完整验收 后续'.split());w.writerows(out)
print(collections.Counter(x[8] for x in out),[x[6] for x in out if x[8]=='NOT_RUN'])
