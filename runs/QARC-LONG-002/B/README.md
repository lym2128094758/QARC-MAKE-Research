# LONG-002/B　固定森林独立优化与聚类稳定性

[完整报告](10_独立最优性验证报告.md) · [实验配置](PLAN.json) · [条件统计计划](stats-plan.json) · [矢量图](forest-stability.pdf) · [图源](report.py)

本目录只涉及旧验证图像的脱敏状态和已发布原始边证据。首次模型推理与图像收集不在复跑范围内。NEXT-018 的原始边证明对分数依赖部分需要本地缓存，见[其口径](../../QARC-NEXT-018/scope.md)。统计和留出没有回看正式测试样本。以用户最新指定的前五个种子作为分组留出，舍弃建议模板中留出用的默认种子。聚类重抽仍使用模板的 831001。

## 运行

在仓库根目录使用 Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1。科研图使用 Matplotlib 3.11.2 和 Microsoft YaHei。H 为本目录变量。

~~~powershell
$H = 'runs/QARC-LONG-002/B'
python -B "$H/independent.py"
~~~

上面的核对不需要模型文件。它读取 NEXT-016 的历史真值表及成员数据、NEXT-018 结果、本目录抽样表和留出证据。不调用原求解器。检查范围为聚类重优化、所选森林的真值回放和留出比较。

~~~powershell
$env:QARC_ASSETS = 'E:/QARC-Research-Assets'
python -B "$H/study.py"
python -B "$H/rerun.py"
~~~

study.py 在发现完整且散列一致的分片时跳过。新环境中若 Git 历史不全，需先取得冻结提交 d95d77e，或直接使用 rerun.py。后者只向临时子目录重算，不会跳过已封存结果，并逐个比较所有产物。三个缓存子路径为 public-rebuild-v1/predictions/vit-full/scores.npz、QARC-NEXT-003/siglip-full/scores.npz、QARC-NEXT-010/resnet-old/scores.npz。脚本读取 NEXT-016/inputs.json 的白名单摘要并按 NEXT-010 既有拟合参数复原分数。未上传模型分数矩阵。

~~~powershell
python -B "$H/tighten.py"
python -B "$H/report.py"
~~~

最后两条应在独立工作副本运行。前者重新输出补充分离、离散逻辑检验和时间戳，后者重绘图并生成配对表。不同整数求解器版本的等优赋值可能不同，必须比较原边实测集合和目标，不能只比较松弛目标。运行日志按阶段分开。report-02 是调整图例间距后按原参数重新制图，非新实验。

## 字段

各分片的记录索引与 NEXT-018 evidence 的同名 JSON 中 records 零基行号一致。选边索引对应其 edges 数组。bootstrap.csv 的 K 为该批抽中图像重复加权后的原阳性数，shared、per_cell、extra 为共享最优、逐格之和、两者之差。active_tie_count 只计至少关联一条原阳性的整块，不剔除该批恰好没有抽中相关图像的块。holdout.csv 使用原阳性损失，regret 为该候选比留出事后最优多损失的记录数。assignments.json 保存每种子的脱敏划分、候选选边和失去的原阳性行号。相同候选按 SHA-256 复用，未把三十个随机森林计作三十个新图像队列。
