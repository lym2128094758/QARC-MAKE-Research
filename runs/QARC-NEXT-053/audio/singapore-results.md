### NEXT-053 音频追加　新加坡独立采集出现真实多解，事件集中在三台设备

【已验证事实】按预先推送的 [acd66cb 方案](runs/QARC-NEXT-053/audio/independent-plan.json)完成 [SINGA:PURA v1.0a](https://zenodo.org/records/5645825) 全部五个媒体分片，合计 4,496,553,479 字节。两片首次超时，保留字节并经 HTTP 206 恢复。[下载记录](runs/QARC-NEXT-053/audio/singapore-fetch.log)及[并行传输](runs/QARC-NEXT-053/audio/singapore-prefetch.log)保留实际过程。所有分片均通过发布者 MD5。6,547 个录音排除两项未定义分类代码和一项元数据不匹配后，剩余 6,544 项均有对应媒体。按编码、解码 16 位 PCM 与 8 kHz 单声道量化三种指纹，内部及对 FSD50K、SONYC 共 1,292 段参照未命中精确重复。[实际准入](runs/QARC-NEXT-053/audio/admission.json)从 14 台设备变为 13 台有效设备。每次整台设备留出，训练折单独选轴、标准化和拟合，44–48 个输出、32–35 条官方直接边。从去重解码到训练和双算法回放耗时 157.22 秒，另有[离线复验](runs/QARC-NEXT-053/audio/singapore-check-20261228-005511.log)。下载时间另计。

【真实实验观察】固定前四、边容差 0.10、允许一次编辑。各档按录音计，告警率分母限于逐项合格录音。

|后台半径|合格数 / 6,544|合格且至少需一次编辑|联合告警|告警设备 / 13|
|---|---:|---:|---:|---:|
|0.15|6,487|70|4|3|
|0.20 主档|6,524|65|8|3|
|0.30|6,542|67|8|2|

主档 $8/6524=0.1226\%$。10 台设备没有主档事件，其余三台分别为 1/145、3/1,374、4/65。后者独占一半事件，排除这台后为 4/6,459。按预先规定保留全部设备。[逐折结果](runs/QARC-NEXT-053/audio/singapore.json)和[脱敏预测](runs/QARC-NEXT-053/audio/singapore.json.gz)由[训练程序](runs/QARC-NEXT-053/audio/singapore.py)生成。第三套[原边穷举](runs/QARC-NEXT-053/audio/casecheck.py)复核全部 19,632 个录音与半径组合，并对阳性穷举撤回和释放。三个半径共 20 条事件，去重为 15 段。全部需两次编辑，保留一次编辑权限时最少撤一项，且均有多个最优撤回选择。主档二、三、四解分别为 4、3、1 条。按官方类别，四条阻碍来自雨和鸟鸣，三条来自小型发动机和喊声，一条来自小型发动机和风。见[逐例证据](runs/QARC-NEXT-053/audio/casecheck.json)。这里描述模型输出上的冲突对，不判定录音中这些声音的真实存在。

【研究限制】该探索支持多解现象能在另一套真实采集和从零拟合的模型上出现。它不证明语义策略获益、跨设备稳定或层级本体完全独立。分类体系源自 SONYC 扩展，缺席仅指未标记，标注主体大多单人，存在大量线性读数裁剪、同设备时间依赖、训练折重用以及近重复风险。原 SONYC 主档仍为 0/259。不能把 20 条事件当成独立样本，不能按事后选中设备计算总体发生率。

【已验证事实】SINGA:PURA 的作者、许可、变换及复核命令见[使用说明](runs/QARC-NEXT-053/audio/operations.md)。按 Ooi 等人发布说明，本批 SINGA:PURA 统计、派生预测及事件证据沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。未发布原始声音、位置或设备身份。运行 python -I -B runs/QARC-NEXT-053/audio/singapore.py --mode check 和 python -I -B runs/QARC-NEXT-053/audio/casecheck.py --check 即可复核分数至告警及各事件的撤回族。
