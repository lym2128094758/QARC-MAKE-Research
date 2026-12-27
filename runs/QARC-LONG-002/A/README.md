# LONG-002 A　多随机种子旧队列复算

[多种子报告](05_多随机种子实验报告.md) · [统计复核](16_统计显著性分析.md) · [逐格数据](06_多随机种子原始结果.csv) · [核验摘要](summary.json) · [分片登记](registry.csv)

## 复现

在仓库根目录使用 PowerShell。参考环境为 Windows、Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1，绘图需要 Matplotlib 和 Microsoft YaHei。主要分片只用单线程 CPU。

~~~powershell
$A = "runs/QARC-LONG-002/A"
$python = "E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe"
& $python -B "$A/bundle.py"
& $python -B "$A/statistics_a.py"
& $python -B "$A/plots.py"
~~~

以上不要求本地分数。bundle.py 验证并恢复 [487 个分片](shards.zip) 到本目录的忽略路径。statistics_a.py 直接读取包，重建状态转移、配对效应、区间、随机流一致性和种子统计。图源输出 SVG、PDF 与 PNG。

从已签名的本地缓存重新执行时，请在没有解包上述归档的干净工作目录运行以下三条命令。完整重算耗时取决于磁盘、内存和 CPU，工作目录中的归档不自动覆盖；新的逐分片时间戳必然不同。run.py 的独占锁使用 Windows msvcrt。归档统计不依赖 Windows 锁。

~~~powershell
$env:QARC_ASSETS = "E:/QARC-Research-Assets"
& $python -B "$A/run.py" --anchor
& $python -B "$A/run.py"
& $python -B "$A/audit.py"
~~~

再次运行 run.py 会校验散列和签名并跳过成功分片。签名含源代码、配置、输入分数、标识顺序、图、固定查询与依赖版本。变更或散列不一致时隔离该模型并记录失败，其他模型继续。成功分片由临时文件替换为工作文件并保存独立散列。若只想检验发布分片的模型来源和主半径判断，先执行 bundle.py，再直接执行 audit.py。比较其他环境时，使用新的工作目录并对比每个分片的 cells、参数及输入指纹，不能逐字节比较含时间戳的回执。

已知来源为 NEXT-010 的 [视觉配置](../../QARC-NEXT-010/visual-freeze.json)、[音频配置](../../QARC-NEXT-010/audio-freeze.json)、[视觉分数与校准索引](../../QARC-NEXT-010/evidence/visual-run-index.json)、[音频分批收据](../../QARC-NEXT-010/evidence/audio-score-summary.json)，通过 [已有的签名输入读取器](../../QARC-LONG-001/datasets.py) 载入旧分析集和拟合集。运行前提交 5ddaec1 锁定因素和实验口径，78d75c3 修复了初次运行的整格乘法溢出。结果文件逐条保留实际运行提交。先验锚点失败文件保留在 failures 中。未上传原始媒体、权重、分数矩阵、音频上传者或图像原标识。

## 位图和时间

每组 dataset-model 的 base-0.json.gz 保存按顺序的脱敏 keys。分片内每个 cells 元素按相同顺序存放 bits，依次是 D、K 和联合无解。各串先 Base64 解码，再以低位优先展开，截取前 N 位。cells 中的 tau 按百分之一计，20 表示 0.20。seed=0 仅为历史或全部拟合参照的标记，不参与种子统计。随机种子的输入数由指纹检查，分母为零时不填条件率。时间戳为主机 UTC。首份通过分片开始到最后一份结束约 83.34 秒，跨锚点和主循环，单分片 monotonic 耗时合计 50.39 秒，未计输入加载。47 个短分片的 monotonic 差为 0，属于时钟分辨率限制，不能据此声称零成本。独立审核另计，未用这些分片时间推断扩展效率。
