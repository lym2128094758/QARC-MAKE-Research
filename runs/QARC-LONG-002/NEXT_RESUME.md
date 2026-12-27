# 复现、状态与恢复

从独立仓库的 research/qarc-018-030 分支根目录执行。需要 Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1，图形另需 Matplotlib 3.11.2、微软雅黑，论文检查需 Poppler。默认工作站的路径可用 -Python 替换。避免使用 Python -O。

~~~powershell
$r='runs/QARC-LONG-002'
& "$r/run.ps1" -Action Start
& "$r/run.ps1" -Action Status
& "$r/run.ps1" -Action Resume
& "$r/run.ps1" -Action Verify
& "$r/run.ps1" -Action Report
~~~

总控负责顺序验收并汇总已有阶段。Start 与 Verify 均执行全部 8 项，Resume 验指纹后只执行有变化或缺失的工作，Status 只读最近心跳，Report 汇总有效与失败回执。独占锁与运行日志在 _runtime 下，单项上限 30 分钟，保留 8 GiB 空间。已提交 STATUS 是一轮完成时的快照。已验收结果不由验收命令自动重训或重打分。

## 从原输入重算

在新工作树中运行，勿改历史回执。旧队列用 QARC_ASSETS 指向获授权的 E 盘资产根。详细散列见 NEXT-016/inputs.json、C/sources.json、各模型协议和各分片回执。

~~~powershell
$py='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
$r='runs/QARC-LONG-002'
& $py -B "$r/A/bundle.py"
& $py -B "$r/A/run.py"
& $py -B "$r/A/audit.py"
& $py -B "$r/A/statistics_a.py"
& $py -B "$r/A/plots.py"
& $py -B "$r/B/rerun.py"
& $py -B "$r/C/verify.py" --local
& $py -B "$r/F/compare.py"
& $py -B "$r/D/sweep.py"
& $py -B "$r/D/structure.py"
& $py -B "$r/D/speed.py"
& $py -B "$r/D/real.py"
& $py -B "$r/D/analyze.py"
~~~

A/bundle.py 解包后 A/run.py 核对并复用检查点。要从缓存重新算随机流，在无 shards 子目录的新工作树先执行 A/run.py。C 从官方下载、重新训练的命令与许可见 C/README.md。独立树和独立虚拟环境见 replica/reproduce.ps1。COCO 扰动使用 public-rebuild-v1/.venv/Scripts/python.exe 执行 D/pixel.py，需已有 CLIP 源和权重、原图、CUDA。每 64 张落盘核对，每种子完成后校验原始行和摘要。只有新工作树且空输出才需重新推理。D/grid.zip 为原始位掩码分片，解压到 D/grid 后可跳过原格；D/structure.py 在它之后运行。图表和统计脚本在新工作树可重新生成，不改变本次提交。独立运行各分支的超时和失败粒度不同，统一队列的超时只管验收子进程。
