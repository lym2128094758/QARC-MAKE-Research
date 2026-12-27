# 音频追加复核

## 离线检查

在仓库根目录用 Python 3.12、NumPy、SciPy。需要 036 的 axis.json、logits.npz、conditions.csv 和 037 的 cohort.json、features.npz、raw_validation_scores.npy、conditions.csv。输入校验在 space.json。运行以下命令。

~~~powershell
$h='runs/QARC-NEXT-053/audio'
$py='E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
& $py -I -B "$h/space.py" --check
& $py -I -B "$h/density.py" --check
~~~

## 新加坡探索队列

仅在指定本机数据盘的独立资产目录下载官方分片。安装到该目录的 deps，不改主环境。其上两层应是研究资产根，需存在 NEXT-010 的 FSD 录音及准入表、NEXT-004 的 SONYC 标注表、QARC-032-042 的 SONYC 首分片。默认的 Windows 入口在脚本目录。状态文件 pilot-status.txt，传输及拟合日志在资产目录。运行期间不要再起同一下载。

~~~powershell
$a='E:/QARC-Research-Assets/QARC-044-055/audio'
& "$h/continue.ps1" -Mode Status
# 首次安装或新环境
& $py -I -m pip install --target "$a/deps" soundfile==0.13.1 cffi==1.17.1 pycparser==2.22 --no-deps
# 仅无存活下载者和拟合任务时，重新检查各分片并续传
& "$h/continue.ps1" -Mode Run
# 生成匿名逐折分数后独立复算，无需音频
& "$h/continue.ps1" -Mode Check
~~~

运行初期 Zenodo API 读取超时，改用官方记录网页及文件下载端点。首次元数据程序中局部集合与摘要函数同名导致 UnboundLocalError，已更名并回放。检查点按压缩媒体文件哈希和实现版本隔离。没有完整分片时拒绝训练。curl.exe 单次超时 1500 秒，按分片最多三次尝试。停止后重新运行 Run 时保留已校验分片和可续传字节。不得把无结果写为零事件。运行日志包含本机路径的错误信息时需先脱敏。

训练与复核按 acd66cb 预先固定的协议执行。存在事件取各有效标注行的并集，未指明细类时保留对应分支的未知。缺席属于未记载该事件的训练目标，不能用来证明真实负例。使用装置留一，在每折训练阶段选择两侧支持均至少为 2 的头，若父子不能同时建模则丢弃该边。头集合可跨折不同。按传感器报告，禁止将多个阈值和共享训练折视作独立试验。音频混合采用等权波形均值，比较编码字节、16 位 PCM 和 8kHz 单声道量化波形，不能排除裁剪或近重复。离线检查重新从冻结的逐折整数分数求解和对比原边，不能替代现场录音审核。

## 来源与许可

SINGA:PURA v1.0a（Kenneth Ooi、Karn Watcharasupat、Santi Peksi、Furi Andi Karnapi、Zhen-Ting Ong、Danny Chua、Hui-Wen Leow、Li-Long Kwok、Xin-Lei Ng、Zhen-Ann Loh、Woon-Seng Gan）。[Zenodo 官方记录](https://zenodo.org/records/5645825)的 Readme.md 指定 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。本目录中该数据的派生元数据统计与聚合结果、脱敏预测如有发布均延用此许可。改动为逐条合并、准入筛查、分组和模型计算。无音频、设备标识、地理位置或文件名对照。SONYC-UST 2.3.0（Cartwright 等）[官方分片](https://zenodo.org/records/3966543)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本次仅对 037 训练结果复核。FSD50K 使用 036 已准入子集的旧分数。

## 本次传输处置

两个 1,000 MiB 分片在第一次各 1,500 秒的超时点分别保留 844,558,590 与 883,415,631 字节。官方端点返回 HTTP 206，已利用原文件断点继续。为避免等待后两片时重复写入，同一台机器本次另用 prefetch.py 协调已启动的下载器，采用独立临时文件。此脚本仅适合一次运行中明确验证的调度进程，不是复现入口。依赖 psutil 7.0.0，正常复现无需安装。只暂停自己的分片调度，不暂停传输，不拆同一分片，不超过四条公开文件传输。临时文件必须通过官方 MD5 才能标为完整，未完成的字节至多作为后续续传输入。正常复现请使用 continue.ps1。遇到整机重启遗留 .prefetch 时，先确认没有运行中的下载或写入者，检查文件名对应和 MD5。若目标分片尚不存在，可将这个临时文件在同目录改回相应分片名供 Run 检验或续传。不得覆盖已存在的分片。
