# 复现和证据索引

## 无需分数的检查

完整克隆独立仓库后，在仓库根目录用 Python 3.12 运行。不要使用禁用断言的 -O 参数。第一条核验已提交文件，并按逐条证据重建混淆计数、组内成员、删边转移和撤回对。第二条只检查数学边界例。

~~~powershell
python runs/QARC-NEXT-016/verify16.py --hash
python runs/QARC-NEXT-016/proof_checks.py
~~~

安装 [本项目已有锁定依赖](../QARC-NEXT-011/requirements.txt) 后，可不读原分数核查超限路径或重绘图表。路径验证检查已给端点及路径，不为原始分数的来源真实性背书。

~~~powershell
python runs/QARC-NEXT-016/certificates16.py --public
python -W error runs/QARC-NEXT-016/figures16.py
~~~

## 完整缓存复算

在单独工作树内运行，避免覆盖已归档的同名回执。需要 Git 历史含 NEXT-011 的源提交以及 [inputs.json](inputs.json) 中指定的本地缓存，缓存不随仓库分发。使用已有 CPU 环境，Windows、Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2。明确使用 UTF-8。默认数据根目录如下，可用环境变量指定等价本地副本。所有命令都从独立仓库根目录开始。

~~~powershell
$env:QARC_ASSETS='E:\QARC-Research-Assets'
$env:PYTHONUTF8='1'
$py=Join-Path $env:QARC_ASSETS 'QARC-NEXT-011\venv\Scripts\python.exe'
$d='runs/QARC-NEXT-016'
foreach ($step in 'freeze','audit16','edges16','contracts16','analysis16','legacy16','certificates16','verify16','proof_checks','figures16') {
    & $py -u "$d/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed $step" }
}
~~~

有缓存时的重建顺序很重要。audit16 需要 010 原始视觉记录和 LONG 校准参数及分片，调用 011 的数据读取与图索引和 013 的映射函数。使用冻结参数，没有再拟合。五折重建使用历史实际入格值，独立矩计算只作比对。整数分数为最近偶数舍入到 $2^{-40}$ 后乘以 $25\cdot2^{40}$，即 $\operatorname{rint}(2^{40}C)\times25$。raw numeric 轨在变换到 $[0,1]$ 后将两项预算都减半，raw equal 和 affine 轨使用同一坐标内的原预算。FSD 按审定录音组的既有样本键复核。实际输入无重复标签，代码遇到原记录重复会停止，避免用错误位序静默去重。

原始运行日志在 [logs](logs/)，数值和输入在 [evidence](evidence/)。时间回执、图形库元数据及本地标准输出可能因环境不同而变化，原件核验应在重跑前执行。SHA256SUMS 覆盖本目录除自身以外的全部交付文件，Git 以 LF 保存文本。源版本按执行顺序为 b65ffb0、385276a、7626d28、7e08982、fc07cec、cfd9ac0，最终公开核查和完整数学说明见本次交付提交。无新随机抽样，旧折和查询沿用历史记录，路径并列按原图索引的确定顺序取一条。无付费 API、训练或新增模型推理。

## 数据字典

压缩文件为 gzip JSONL。编号均为从零开始的轴下标。单位键按 LONG 既定的域和样本标识摘要生成，视觉跨图可在同域联结。数值除 CSV 明列比例及小数预算外，见证中的分数、冲突与阈值均为整数格点。Q、D、K 依次表示查询集合、全部单查合格、合格且联合超限。

| 文件 | 一行的内容或用途 |
|---|---|
| [confusion.csv](evidence/confusion.csv) | 主索引 cell，含来源、图、模型、映射、查询族、名义及实际大小、预算、矩阵。音频变体的 recipe 是原图变体编号。 |
| [members.jsonl.gz](evidence/members.jsonl.gz) | [cell, u, 有序查询, 归档D, 判据D, 原边D, 归档K, M, 最大直接冲突, 一条最坏路径]。M 为零时空路径。 |
| [axes.json](evidence/axes.json)、[edges-by-axis.json](evidence/edges-by-axis.json) | 轴下标到标签的映射与原始视觉边。OI 对应 common，COCO 对应 coco。FSD 边及删除方案在 [LONG 音频索引](../QARC-LONG-001/evidence/audio.statistics.json)。 |
| small-exceptions、skipped | 小束不能直接应用全图阈值的实测记录、原始未评记录。后者为空。 |
| k2-search | [图, 模型, 来源, τ, u, 违反两端, M, 路径]，只作事后逻辑诊断。 |
| graph-budget、multi、deletions | 图与尺度、每条件阳性及参与数、每条入边的删除结果。deletions 含条件零效应边，替代路径长度空白表示断开。 |
| edge-switches | [cell, u, 被删父, 被删子, D前, K前, D后, K后, 相关候选路径]。每条路径同时给出替代路径或 null、原始端点分数差以及固定状态下两端半径和。候选路径本身不承担因果判定。 |
| positive-paths、forest | 前者为 [cell, u, 经过多父, 至少一种单删消失, 同一孩子两条入边分别必要, 查询, 全部固定冲突的代表路径]，后者为 [cell, u, 兼容路径集]。 |
| obstructions | [cell, u, 查询, 最少数目的阻断证书]，每项为 [路径, 首点分数, 末点分数]。与森林证书目的不同。 |
| siglip、siglip-paired | 逐样本 JSONL 提供映射、路径、端点、必改与剩余冲突。CSV 为分位、比例、配对统计。未合格时不把必改字段当成 K。 |
| contracts、reduction | 双撤回合同及并列最少撤回集。退化检验为 [图, u, 最少修改, 违反对数]。 |
| legacy、legacy-switches | 使用 legacy.csv 独立的 cell 编号。变化为 [cell, u, 查询, D, K, 旧D, 旧K]。 |
| papers.json | 阅读的 PDF 下载地址、长度和 SHA-256，期刊版和预印本不得混用页码。 |

## 运行异常和修正

1. 研究输入和主计算无样本级分歧、无跳过记录，没有用修改预期值消除差异。独立程序共享缓存、标签轴、图边表和旧映射参数。分母比较独立于历史标志，未做外部人员签核。
2. 初次整理网页检索结果时解析器把返回文本错当成对象，改为处理文本后重新检索。一次论文摘录辅助命令换行转义错误，已按原文件逐页重读。部分网页直读失败，13 个原始 PDF 改由公开来源获取并核摘要。Dechter 为扫描件，核读印刷页 69。Fulkerson 直取 403，使用索引的原文。Luss 与 Rosset 只核到摘要，列为待补，未据此作定理判断。
3. 初版 SVG 带行末空格，清理时系统默认解码把 τ 和间隔符读错，生成器提示缺少字形 34815、36335。中间提交 dfcb72f 保留该问题，cfd9ac0 从原始 UTF-8 源恢复，明确编码并用警告即失败模式重绘全部格式。使用最终版图，勿引用中间件。
4. 多父结论为本轮新增探索性推断，事后增加的全端点双查询搜索、逐事件森林证书、旧限幅敏感性与最小路径数均单列。未将其回填为预注册结果。
