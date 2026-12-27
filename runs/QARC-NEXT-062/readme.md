# QARC 历史遗留问题内部复现包

解压到可写的空目录。建议 64 位 Python 3.12、双核 CPU、4 GiB 内存、2 GiB 空闲磁盘。无需显卡、图像、音频或模型。Windows PowerShell 在包根运行 `.\run.ps1`，Linux 在包根执行 `sh run.sh`。首次自动创建 .venv 并从已配置的 Python 包源安装锁定版本。已有依赖时可离线运行 `python -I -B -X utf8 runs/QARC-NEXT-062/replay.py Verify`。外部先对照仓库 065/checksums.txt 核对包摘要。

Verify 全量重算，Start 同样前台启动，另一个窗口 Status 检查，Stop 在当前步骤结束后停止，Resume 核对输入和历史回执后续跑，Report 汇总。可用 PowerShell 隐藏进程运行，见 14 号说明。每次在 receipts 创建独立子目录，last.json 是最近回执。执行前核对 INDEX.json 中每个输入与程序，失败记入日志并至多重试一次。成功显示 PASS 才算通过。可检验篡改拦截，但请只操作副本。

## 范围

1. 058 对同 ID 重建的 3,000 张图核对四预算反链、238 条 L0 和 87 条 L1。HiGHS 对偶单纯形与内点分别用一和二线程环境，底层求解器实际并发取决于安装版本。062 用另一实现 NetworkX 整数网络单纯形求解，不调用 HiGHS。
2. 058 重算旧指标定义下的 F1、宏 AP、覆盖和配对表。历史 v1 仅核对汇总。样本顺序和标注仅以匿名数组下标表示。不得重识别。对比输入为恢复 64 个原图字节前冻结的同 ID 版本，历史原分数仍缺。
3. 060 复核原掩码和替代口径，061 复核新加坡与美西逐设备、站点结果。064 抽检归档主线统计，不含 NEXT-007 逐样本内容。
4. 本包不做推理训练、人工标注或外部签核。签核空表位于 runs/QARC-NEXT-062/signoff.csv。回执只说明持有此环境的人运行过程序。内部在 Windows 3.12.14 实测，Linux 脚本未做跨机验收。

## 归属

历史研究源自 Deep-FlowQuiet/CASM 的 MAKE 总纲和 v1 脚本 dfa52ae。图像类别、标注和分数基于 Open Images V4 验证图像，https://storage.googleapis.com/openimages/web/download_v4.html 。新加坡派生分数和统计源自 Ooi 等 SINGA:PURA，https://zenodo.org/records/5645825 ，按 CC BY-SA 4.0 沿用，变换为去重、分折、拟合及量化。美西声景评分源自 Weldy 等 https://doi.org/10.5281/zenodo.8047850 ，按 CC BY 4.0 使用。详细作者和处理见 061/README.md。许可文本见 https://creativecommons.org/licenses/by-sa/4.0/ 和 https://creativecommons.org/licenses/by/4.0/ 。
