# QARC 044–055 复现与继续运行

建议先核对仓库 research/qarc-044-055 下 runs/QARC-NEXT-055/checksums.txt 的 SHA-256。11 和 12 分别对应 full.zip 和 core.zip。解压到两个不同的空目录。以下命令在解压根目录运行，路径可含空格。完整包包括 044–055 的阶段材料和必要旧依赖，精简包聚焦离线验证。两个包均排除包自身、打包后回执、媒体、模型、私有映射、标注数据库和外部论文。历史叙述中的其他相对链接请从独立研究仓库打开。05–10 为分主题选集，仅支持索引检验，交叉引用请用 11 或仓库。

## 一键核验

~~~powershell
$P='E:\QARC-Research-Assets\QARC-032-042\isolated\Scripts\python.exe'
& $P -I -B -X utf8 .\runs\QARC-NEXT-055\verify.py
~~~

换设备时以 64 位 Python 3.12 新建 venv，安装 numpy==2.3.5 scipy==1.16.3，将 $P 指向该环境。实际环境 Python 3.12.14。禁止 -O。核验器逐文件校对 INDEX.json，在临时副本上重算，预留 2 GiB 磁盘；仅校验文件可加 --index-only。完整检查覆盖固定的 15 项队列、三类结构、独立容量 LP、最佳响应、音频原边及逐例撤回、三组模型迁移的动作族、追加两模型的 83,792 条状态和 444 条版本分歧。输出 PASS all 表示上述范围通过。分数至告警、动作和区间的复核不等价于下载原始媒体、复训或真实标注。锁定的是计算输入与版本，不为历史文本或人工作证。从 Git 新克隆若检验原始字节摘要，请使用 11/12 内部文件，避免自动换行转换。

## 持久队列

~~~powershell
$Q='.\runs\QARC-NEXT-054\run.ps1'
$S=Join-Path $env:LOCALAPPDATA 'QARC\checks-055'
& $Q Start -Python $P -State $S
& $Q Status -Python $P -State $S
~~~

按需要将 Status 换为 Stop、Resume、Report 或 Verify。Start 启动隐藏进程，Stop 在当前子任务退出后停止，Resume 核实版本、已成功任务及日志摘要，只跳过有效项。Verify 前台重算，Report 生成 report.md。状态目录内含 state.json、heartbeat.json、monitor.jsonl、历次回执及日志。一次只对同一状态目录启动一个工作进程。若中断，先看心跳与日志，再 Resume。检查输入不符时回到原包，禁止重制锁来通过测试。队列单任务限 600 秒、最多两次尝试，自动检查可用内存与磁盘。它只做离线核验，不下载、不投票、不推送。

## 本机全流程的分层入口

以下命令须在保留相应资产和旧依赖的独立研究仓库副本内按需执行。输出会写入副本同名阶段目录，先保留原回执。默认资产根目录 E:/QARC-Research-Assets。本轮图像在 QARC-044-055 的 oi 与 coco 下，旧分数、权重、校准和人工标注源见 045/extract.py、050/inputs.json、051/additional-plan.json、051/versions-extra.json。不要换入 NEXT-007 资产。冻结抽样见 050/PLAN.json，pilot、A、B 不可混合。分数矩阵在本机，包内仅有脱敏事件分数及逐图状态。

~~~powershell
$Py='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
$GPU='E:/QARC-Research-Assets/public-rebuild-v1/.venv/Scripts/python.exe'
$F='runs/QARC-NEXT-051'
& $Py -I runs/QARC-NEXT-050/events.py
& $Py -I runs/QARC-NEXT-052/stats.py 045 050
& $Py -I runs/QARC-NEXT-052/plots.py
& $Py -I $F/pricing.py
& $Py -I $F/price_check.py
foreach($m in 'siglip','oidv2'){
  & $Py -I $F/additional_measure.py $m
  & $Py -I $F/external_check.py $m
  & $Py -I $F/scale.py $m
}
& $Py -I $F/version_check.py
& $Py -I runs/QARC-NEXT-053/audio/singapore.py --mode check
& $Py -I runs/QARC-NEXT-053/audio/casecheck.py --check
~~~

若须恢复缺批，ViT、RN50、SigLIP 各自使用 GPU 环境运行 050/predict.py、051/rn50.py、051/additional.py siglip。监督模型用 TensorFlow 2.20.0 的本地环境 E:/QARC-Research-Assets/QARC-NEXT-009/tf-env/Scripts/python.exe执行 051/additional.py oidv2。先确认权重、图像摘要、软件版本与日志对应。不要在不同精度或处理器配置间共用未核对的缓存。音频执行 053/audio/continue.ps1 -Mode Status 或 -Mode Run，依赖官方分片及以往去重参照，详见该目录 operations.md。不要重跑一次性的 prefetch.py。SINGA:PURA v1.0a 出自 Ooi 等人，来源 https://zenodo.org/records/5645825 ，其派生证据按 CC BY-SA 4.0 提供。

盲标先读 049/使用说明.md。在原工作区由管理员运行 049/Start.ps1 Verify 和 049/NewA.ps1 Verify。需两名独立判断者及争议复核，Annotate 和 Export 仅在本机管理。交给标注者的界面须隔离研究记录和所有策略输出，禁止转发含真实图像和映射的私有库。盲标未完成前，任何补全模拟均不能改写直接标注结果。
