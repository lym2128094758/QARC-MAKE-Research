# 复现说明和证据字典

## 从仓库直接复核

完整克隆后在根目录依次运行。使用 Python 3.12，不要启用 -O。前三项只用标准库。公开验证可以复核已给证据和最优性，重建输入分数仍需原始缓存。

~~~powershell
python -X utf8 runs/QARC-NEXT-016/verify16.py --hash
python -X utf8 runs/QARC-NEXT-016/proof_checks.py
python -X utf8 runs/QARC-NEXT-016/followup/public.py --hash
~~~

[public.py](public.py) 重算两个清单、限幅分层计数、逐路径阈值、真值表、原阳性键、去重集合、必要边证据与所有状态变化。对每条记录，检查所有局部选父赋值与压缩后函数一致。把变量集合相交的函数归成块，在各块内穷举，块间没有共享变量，故最优值可加。不使用 SciPy、消元代码或输入分数。参见 [无清单模式日志](public-01.log)。

## 从本地真实资产重建

使用单独的完整检出副本，避免改写归档。环境与 [主轮说明](../RUN.md) 相同。输入来自 [178 项快照](../inputs.json)，父目录 SHA256SUMS 绑定于 6c6506e 的内容。与实验相关的代码在运行前分别提交为 7f74f67、f875450、a8e2549。仅有 CPU 计算，无新增下载数据或模型推理。源文件哈希与各主程序内部耗时见对应日志。主程序内部计时不包含共用输入锁验签、绘图与归档，未测峰值内存。

~~~powershell
$env:QARC_ASSETS='E:\QARC-Research-Assets'
$env:PYTHONUTF8='1'
$py=Join-Path $env:QARC_ASSETS 'QARC-NEXT-011\venv\Scripts\python.exe'
$base='runs/QARC-NEXT-016/followup'
foreach ($step in 'radius','global_forest','pairs','public','plot') {
    & $py -u "$base/$step.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed $step" }
}
~~~

- [限幅](radius-01.log) 25.79 秒。[固定森林](forest-01.log) 82.89 秒。[反例配对及去重](pairs-01.log) 18.27 秒。日志中 common 的 first/last 回放包括三格原生轨，主表通过 source=010 取子集。原生固定查询两档限幅属于新复算，只有 archive-own 有历史单锚参照。全套轨均执行逐锚原边检查。
- [绘图](plot-01.log) 只依赖 [森林汇总](forests.csv)、[限幅汇总](radius.csv) 与 Matplotlib。不同环境中的字体、矢量元数据、同分最优解或同分匹配见证可能不同。先验签原件，在副本重算后用不带 --hash 的 public.py 比较数学约束。不可用新摘要覆盖原件来证明相同。
- 若必须重新获得原缓存，按上一轮协议和权限办理。当前目录不分发图片、音频、完整分数矩阵或第三方论文。只使用原有脱敏样本键，图轴和边分别见 [axes](../evidence/axes.json) 和 [edges](../evidence/edges-by-axis.json)。

## 文件

压缩 JSONL 每行一个数组或对象。条件编号从 0 起。除半径实验使用其本地 [cell 编号](radius.csv) 外，均对应 [父级条件表](../evidence/confusion.csv)。整数单位为 $25\cdot 2^{40}$，闭区间等号通过。时间日志不作为数值证据。

| 数据 | 字段和单位 |
|---|---|
| [radius](radius.jsonl.gz) | 限幅格，样本键，M，查询端点最大冲突，判据，原边迭代，归档或 null，查询轴下标。共 163,278 行 |
| [factors](factors.jsonl.gz) | 原格，键，查询，全部阻断路径及首尾分数，相关子节点，按各父 MID 升序的笛卡尔积展平的真值。主集合 3,701 条，另有原生 14 条 |
| [parents](parents.json) 和 [optima](optima.csv) | 按图及范围给出多父节点到父节点的选择及目标值。primary 取 010，plus-native 再加 LONG 原生三格，cell-i 单格 |
| [forest-switches](forest-switches.jsonl.gz) | 格，键，森林策略，原 D、K，新 D、K。仅 11,751 条有变化，其他沿用 [原始逐键状态](../evidence/members.jsonl.gz) |
| [pair-witnesses](pair-witnesses.jsonl.gz) | 图，范围，子节点，两个必要父节点，两条记录的格及键，分别删对应父边后的可释放节点。173 对含不同范围重复使用，每个范围内互斥。gap 为精确最少损失减已配对数，不能解释为规划器误差 |
| [dedup](dedup.jsonl.gz) | 图，去重阳性总数，最大保留数，损失数，代表键，所选父节点。仅作事后敏感性检查 |

## 补充检索

在 [主检索记录](../创新性对照.md) 外，使用以下英文查询。文献 SHA256 为本轮读取的 PDF 字节摘要。未找到同题工作不能当作首创性证明。

- Vens Schietgat decision trees hierarchical multi label classification DAG hierarchy tree multiple parents paper pdf HMC DAG versus tree。核对 [Vens 等 §4](https://kt.ijs.si/DragiKocev/repos/PCTsHMC.pdf#page=10)，PDF 10、12、16 页。644d108308ceb8a445af45cbeba085f41b17eff34e91a9f6909c086bf73b2028
- max-sum variable elimination bucket elimination Dechter 1999 pdf theorem optimization induced width。核对 [Dechter §8](https://ics.uci.edu/~dechter/publications/r76A.pdf#page=32)，印刷页 72 的定理 11。89da0445f8e0aca024fc9e3eaad95df31913c1c59bb3bb3aad41cac02a013150
- multiple inheritance hierarchies directed acyclic graph single parent hierarchy spanning tree hierarchy multilabel path preserving taxonomy arborescence approximation DAG reachability preserving branchings NP-hard。未凭检索结果判定本目标的复杂度下界。
- "Bounded isotonic regression" "10.1214" Luss Rosset pdf EJS 2017。[出版商](https://doi.org/10.1214/17-EJS1365) 再次返回非 PDF，仍只采用 [机构摘要](https://research.ibm.com/publications/bounded-isotonic-regression)，没有引用未读定理。
