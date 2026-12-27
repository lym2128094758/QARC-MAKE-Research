# 启动、状态与断点恢复

在专用 worktree 下执行。状态和重试目录默认位于 `E:/QARC-Research-Assets/QARC-LONG-001/state`。新评分使用已推送并回读的冻结提交。模型权重和得分沿用已授权资产。Python 3.12 环境沿用 NEXT-011，GPU 无新推理任务，两个 CPU 工作者各限一线程。

```powershell
$Runner = 'E:/QARC-Research-Assets/QARC-LONG-001/work/runs/QARC-LONG-001/run.ps1'
& $Runner -Action Smoke
& $Runner -Action Start
& $Runner -Action Status
& $Runner -Action Resume
& $Runner -Action Verify -Task cal-OI-siglip-primary
& $Runner -Action Aggregate
```

- 启动和恢复返回后台 Python PID 及 stdout/stderr 路径。进程使用独占系统文件锁，主状态每 10 秒刷新一次，退出后系统释放。恢复保留首次起点，已验收分片必须匹配代码、配置、输入和产物哈希。尾段预留 30 分钟。
- 验证单项使用隔离目录。仅重建汇总读取已有回执，并可在 `plot_long.py` 输入 `evidence/results.json` 后重画全部图。
- 四类报告的内置区间分别为 Wilson、按图像/录音组配对的 2,000 次重抽样及描述性计数。分片记录独立核验。分片中止可查看最后一个标准错误。原始样本索引和分数不纳入发布。
- 阶段发布采用非交互 HTTPS、路径检查和远端快进。并发分支冲突时，本地结果留在专用任务分支。远端回执保存在状态目录。
