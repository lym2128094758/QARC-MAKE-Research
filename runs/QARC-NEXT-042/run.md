# 复现与继续运行

本机独立仓库为 E:/QARC-MAKE-Research，分支 research/qarc-032-042。原始媒体、A0 清单、下载回执和标签映射在 E:/QARC-Research-Assets/QARC-032-042，不能随审查包转发。未使用 NEXT-007 逐样本数据。所有命令从研究仓库或解压包根目录执行。长日志位于状态目录，每次尝试使用不同名称。

## 本机一键复核

PowerShell 中执行下列代码。状态文件和实验输入分开。Resume 核对已有输出、输入及环境摘要，跳过已验收项。Verify 强制重做验证，不重新训练。

~~~powershell
$a = 'E:/QARC-Research-Assets/QARC-032-042'
Set-Location 'E:/QARC-MAKE-Research'
$run = './runs/QARC-NEXT-041/reproduce.ps1'
$options = @{State="$a/queue"; Python="$a/isolated/Scripts/python.exe"; Full=$true; Baseline="$a/baseline.csv"}
& $run Start @options
& $run Status @options
& $run Resume @options
& $run Verify @options
& $run Report @options
~~~

Start 及 Resume 可由独立 PowerShell 进程执行。需要后台运行时使用下列命令。请用 Status 核对 live 和各步骤状态，检查 receipt.json 的 passed。某项失败自动再试一次并继续其余步骤。进程退出后 live 为 false 是正常现象。

~~~powershell
Start-Process -WindowStyle Hidden -FilePath "$a/isolated/Scripts/python.exe" -ArgumentList @('-I','-B','runs/QARC-NEXT-041/queue.py','Resume','--full','--state',"$a/queue",'--pin','runs/QARC-NEXT-041/full-sha.json','--baseline',"$a/baseline.csv") -WorkingDirectory (Get-Location).Path -RedirectStandardOutput "$a/resume.out" -RedirectStandardError "$a/resume.err"
~~~

## 全新机器和外部复核

使用 Python 3.12。完整包解压后运行以下命令，首条在 Windows 下单独建立环境，固定 NumPy 2.3.5、SciPy 1.16.3、Pillow 12.1.0。无网络时提前安装 requirements.txt 所列依赖并传入 -Python。无需完整媒体即可使用默认 5 项验证。完整 8 项另需上游原始 A0 CSV，SHA-256 为 69c4302c5a6feed5779a1a93f2cd205c732e06e0b040e3441cf1e8c630072a38。原始对象不可访问时不要用 GitHub 预览复制的内容。

~~~powershell
./runs/QARC-NEXT-041/reproduce.ps1 Verify
./runs/QARC-NEXT-041/reproduce.ps1 Verify -Full -Baseline 'D:/data/baseline.csv'
python -I runs/QARC-NEXT-043/verify.py
~~~

精简包不依赖原始目录。解压后在 Python 3.12 环境中执行以下两条命令。它只重放已发布见证、分组记录和脱敏特征，不用于声称从媒体复跑。完整包也可执行。

~~~powershell
python -m pip install -r runs/QARC-NEXT-041/requirements.txt
python -I runs/QARC-NEXT-041/mini.py
~~~

预期为原始 031 输出 1,055 个字段一致、队列 38/749/1,104、共同位置数 0、FSD 原七段和新增非雨声三段、城市录音 777 次条件判定、森林损失 33/30/0、单位代价 10 条差异、迁移 81 个事件。离散判定必须相同，统计浮点误差阈值 1e−12，岭回归独立线性求解误差 1e−10。精度扰动另列。打包归档的 SHA256.json 覆盖除该文件自身以外的每一项，外部签核表 runs/QARC-NEXT-041/signoff.csv 保持空白。

## 本地原始研究重算

下列研究程序会写入各自任务目录，先在新的独立工作树运行，使用原始依赖和已授权缓存。只需核验结果时使用上面的复核队列。旧研究程序还需完整独立仓库的历史模块。不得把下一条命令指向 CASM 工作区作为输出。

~~~powershell
$p='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
$gpu='E:/QARC-Research-Assets/public-rebuild-v1/.venv/Scripts/python.exe'
& $p -I runs/QARC-NEXT-032/replay.py $a E:/CASM
& $p -I runs/QARC-NEXT-032/second.py "$a/baseline.csv" "$a/second-local.json"
./runs/QARC-NEXT-033/Start.ps1 -Mode Verify
./runs/QARC-NEXT-033/Start.ps1 -Mode Audit
& $p -I runs/QARC-NEXT-034/actions.py
& $p -I runs/QARC-NEXT-035/label_value.py
& $p -I runs/QARC-NEXT-035/certify.py
& $p -I runs/QARC-NEXT-035/conflicts.py
& $p -I runs/QARC-NEXT-035/versions.py
& $p -I runs/QARC-NEXT-036/verify.py
& $p -I runs/QARC-NEXT-037/verify.py
& $p -I runs/QARC-NEXT-038/prefix.py $a E:/CASM
& $p -I runs/QARC-NEXT-038/contrast.py
& $p -I runs/QARC-NEXT-038/selection.py
& $p -I runs/QARC-NEXT-039/calibrate.py
& $p -I runs/QARC-NEXT-040/verify.py
& $gpu -I runs/QARC-NEXT-041/precision.py (Get-Location).Path
& $p -I runs/QARC-NEXT-042/figures.py --rebuild
& $p -I runs/QARC-NEXT-043/transfer.py
& $p -I runs/QARC-NEXT-043/verify.py $a
~~~

盲标前在管理员端核对 private/crosswalk.json 与原图哈希。首次重建依次使用 Start.ps1 的 Recover、Audit、Expand。仅提供桌面独立工具给核对者，双击“开始盲标.cmd”。管理员待核对者离开后再导出。原图和个人答卷不在公开包中。

从公开媒体再建历史图像时，先按 NEXT-002 的 public-source.json 准备完整 V4 元数据、标签、官方 CLIP 和权重。依次调用 recover.py、alternate.py、infer.py，参数均为 $a，最后一项使用 $gpu。下载回执按图检查，模型按 64 张分片保存。一旦来源字节不同，停止沿用原研究版本并另开版本。声音重建见 036/panns.py 与 037/sonyc.py 及根研究记录的来源和预处理约束。图表从 visual.json 重绘，需 matplotlib 和中文字体。完整项目中执行 package.py 可重建两个审查包。压缩包无需包含任何上游私有原件。
