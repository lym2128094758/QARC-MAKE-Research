# 运行与续跑说明

## 独立重算

推荐用 10 号包。11 含本轮研究工作文件，12 精简为复算输入与主要结论。均不带原始媒体、权重、人工票或私人关联表。对照独立分支 runs/QARC-NEXT-065/checksums.txt，按 reproduction、full、core 对应 10、11、12。先用 Get-FileHash 核对外包 SHA-256，再分别解压到不同可写空目录。勿从 Git 文本检出结果替换包内输入，换行符也参与哈希。解压后的 README.md 说明数据授权。

Windows 需要 64 位 Python 3.12，建议 4 GiB 内存、2 GiB 可用磁盘。以下在解压目录 PowerShell 中执行。首次安装需能访问软件包源。

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 Verify
.\run.ps1 Report
~~~

后台启动与其他窗口的控制命令如下。一次只启动一个任务。首次安装完成后再查询。Stop 在步骤边界生效。Resume 核对输入与回执，不要同时执行下列所有命令。

~~~powershell
Start-Process -WindowStyle Hidden -FilePath powershell.exe -WorkingDirectory (Get-Location).Path -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File .\run.ps1 Start'
.\run.ps1 Status
.\run.ps1 Stop
.\run.ps1 Resume
~~~

Linux 使用 sh run.sh Verify，需 python3.12 和 venv，未在 Linux 实机验收。已有 numpy 2.3.5、scipy 1.16.3、networkx 3.5 的 Python 3.12 可离线执行以下命令。

~~~text
python -I -B -X utf8 runs/QARC-NEXT-062/replay.py Verify
~~~

核对 receipts/last.json 的 state、8 项结果和时间戳子目录日志。确认 PASS 后由外部复现者自行填写 runs/QARC-NEXT-062/signoff.csv。错误保留日志。遇旧环境版本不符请换空目录或向 run.ps1 指定 -Python 与准备好的解释器路径。正式验证不能用 -O。自动安装实测回执见[记录](runs/QARC-NEXT-062/installer.json)。两种线程环境不保证底层库实际并发。

## 原机器研究复算

仅在独立研究仓库和授权资产副本中执行，先复制本轮输出到新目录并保留旧回执。新建工作目录需要复用原缓存层级和同卷硬链接，禁止改写链接目标。普通核验只运行上节。以下是原始推理和统计顺序，不能在外部包中直接重做。

~~~powershell
$v='E:/QARC-Research-Assets'
$d="$v/QARC-056-065"
$py="$v/QARC-NEXT-011/venv/Scripts/python.exe"
$g="$v/public-rebuild-v1/.venv/Scripts/python.exe"
$env:QARC_VAL_DIR="$d/same-id"
$env:QARC_PAPERS_DIR="$v/QARC-032-042/A0/papers"
& $g -I -B runs/QARC-NEXT-057/rescore.py
& $py -I -B runs/QARC-NEXT-058/legacy.py
foreach($n in 'export_calibration_metadata','verify_l0','verify_l1_cert','step0_confirm','m6_extended'){
 & $py -B "$d/scripts/$n.py"
 if($LASTEXITCODE){throw $n}
}
& $py -B "$d/scripts/eval_backbone.py" "$d/same-id/scores601_rn50_crossfit_1020.npz" "$d/same-id/rn50_eval_results.json"
& $py -I -B runs/QARC-NEXT-058/rebuild.py control m4 conditions
& $py -I -B runs/QARC-NEXT-058/tables.py --prepare
& $py -I -B runs/QARC-NEXT-058/plots.py
& $py -I -B runs/QARC-NEXT-058/verify.py
& $g -I -B runs/QARC-NEXT-057/update.py
& $py -I -B runs/QARC-NEXT-057/inventory.py
& $py -I -B runs/QARC-NEXT-065/matrix.py
~~~

上游脚本只读取 dfa52ae 的 paper-MAKE-E-L0/repro/scripts，eval_backbone.py 需同版本副本。推理沿用本机 lib 及模型缓存，版本和时间见[推理日志](runs/QARC-NEXT-057/rescore1.log)。同 ID 队列以最初 2,825 张精确为准，update 单列后续 64 张。rescore 与 legacy 按输出摘要跳过已完成任务，在资产子目录创建 STOP 可阻止继续启动下一项，恢复前确认已移走该标志。不要把冻结正式队列传给脚本。

人工复核见 07 的操作说明。059、060、061 的详细流程分别见[标签](runs/QARC-NEXT-059/findings.md)、[撤回](runs/QARC-NEXT-060/findings.md)、[音频](runs/QARC-NEXT-061/README.md)。媒体仅在授权盘使用。历史缺口获得原文件后先按 04 的摘要验真，独立建版，禁止覆盖现有结果。