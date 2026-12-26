# NEXT-007 正式执行说明

项目实验负责人针对上一条提出的正式运行请求回复「同意」。批准范围为 [任务书](../../tasks/QARC-NEXT-007.md) 中的单项发生率分析。批准登记时间见 [approved.json](approved.json)，为收到消息后的首次登记时间。基线代码 da396eb9fbcce8ed03bb76759fea7efa3a84628d，复用 NEXT-006 的协议、参数及执行器。批准时尚无正式结果。只写本独立仓库与本机新输出目录。

## 本地执行

从 main 拉取本次冻结提交并记录 SHA，检查无同一任务正在执行或已完成。先核对 approved.json 原始字节 SHA-256 为 `3139c7d2f810f6cb40d6479097898c96b26530b444cee34f511c9fd35da22cc6`，参数及协议按 lock 核验。若换行转换破坏哈希，从同一提交按 Git 原始字节恢复到隔离工作树，不修改锁值。沿用 NEXT-006 已验证的 Python 和 GPU 环境，以下为仓库根目录 PowerShell 7 命令，python 指向该环境。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$assets = 'E:/QARC-Research-Assets'
$src = 'runs/QARC-NEXT-006'
$cfg = 'runs/QARC-NEXT-007/approved.json'
$out = "$assets/QARC-NEXT-007"
if ((Get-FileHash $cfg -Algorithm SHA256).Hash -ne '3139c7d2f810f6cb40d6479097898c96b26530b444cee34f511c9fd35da22cc6') { throw 'Configuration mismatch' }
if (Test-Path $out) { throw 'Inspect existing run before resuming' }
python -B "$src/confirmation_gate.py" --config $cfg
python -B "$src/next007_score.py" --config $cfg --execute --assets $assets --out "$out/inference"
python -B "$src/next007_evaluate.py" --config $cfg --execute --assets $assets --score-receipt "$out/inference/score-receipt.json" --scores "$out/inference/scores.npz" --parameters "$src/evidence/vit-parameters.json" --out "$out/eval"
```

检查器单独运行时只预检，不会打开数据。两个入口显式传入 --execute 才执行。中断时核验已有回执与绑定后按同一配置续跑，不删除证据。若有配置或代码冲突，先记录原因，不静默更换口径。

## 复核及交付

依任务书独立核验全部 K、异常和至少 30 张按 SHA-256(ImageID) 排序的抽样图，复算逐图统计，主结果与探索结果分列。只用真实样本。不得在 test 重拟合、选阈值或追加比较。上传中文报告、数值证据、独立校验和运行回执，原始媒体、权重和完整分数矩阵留本地。保留批准配置不变。更新任务状态，推送后回读 main，报告 SHA、K/D、D/N、K/N、不可行及未决项。
