# 复核与继续运行

在独立研究仓库 research/qarc-067-080 或桌面 14 号完整审查包解压后的根目录运行。使用 Python 3.14.5、NumPy 2.4.6、SciPy 1.17.1、NetworkX 3.6.1、igraph 1.0.0、psutil 7.2.2。首次可在独立环境运行下列安装命令。默认队列离线，不读取图片、权重或人工投票。

~~~powershell
python -m pip install numpy==2.4.6 scipy==1.17.1 networkx==3.6.1 igraph==1.0.0 psutil==7.2.2
python -B runs/QARC-NEXT-080/queue.py --fresh
~~~

本机已将 igraph、psutil 装到独立资产目录。直接运行以下命令可复用本机包，不必再安装。

~~~powershell
$env:PYTHONPATH="E:/QARC-Research-Assets/QARC-067-080/lib"
$env:QARC_WORK="E:/QARC-Research-Assets/QARC-067-080/jobs"
python -B runs/QARC-NEXT-080/queue.py
python -B runs/QARC-NEXT-080/queue.py --rebuild
Get-ChildItem "$env:QARC_WORK/*/*/heartbeat.json" | Get-Content
~~~

默认 13 项校验，--rebuild 另在隔离目录求解及计时。--fresh 忽略步骤通过标记，分类器已有完整分片仍复用。若要求从零重建，请指向新的 QARC_WORK。相同命令重启从相同内容键续跑；每次调用每项最多执行一次，失败保留日志并继续独立项。单步限 1200 秒，低于 400 MiB 可用内存或 500 MiB 空盘暂停启动，运行中低于 200 MiB 中断该步。不要同时向同一键写入。输入键包括代码、数据、Python 和数值依赖版本。默认工作目录在系统临时目录。日志、心跳、检查点和逐步摘要在工作目录的 verify 或 rebuild 下。不支持 -O。新机器或库版本变化可能影响最优解择取与顺序，优先看证书再对比原始字节。

首版隔离队列 25 项通过，随后增加 077/value.py 及独立 --check，更新后默认 13 项通过。首轮回执不是新增两项的执行记录。--rebuild 中的 075 采用再生成后逐表 --check，076 需要私有资产与单独 3.12 环境，见 076/README.md。067/fetch.py 是可选联网程序，不在队列内。旧版慢速基准 bench_old.py 只为留证。

不装科学计算包时可用核心 15 号包，运行 python -I -B runs/QARC-NEXT-075/verify.py 和 python -I -B runs/QARC-NEXT-077/value.py --check。其余专题包是子集，完整重建请使用 14。用 Git 分支的 package.py 加一个空输出目录参数可从 HEAD 再打包。所有 ZIP 均检查 CRC、独立解压、逐文件 SHA-256 并用解压后的入口做复算。审查包不含原图、标签身份连接、模型、付费接口或原作者仓库。
