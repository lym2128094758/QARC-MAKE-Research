### NEXT-059　P03 的真实标签与人工判断

【部分解决】历史待核列表中有 33 个位置，三个同图同 MID 的重复位置分属两个轴，合并成 30 项、20 张图。自然队列的 341 个主差项与其他规则合并成 343 项、193 张图。两库有五个共同概念，但图像 ID、文件摘要和方向归一后的 RGB 像素摘要的跨库交集都为空。合计 373 项、213 张图，不得因类别相同转移判断。[去重结果](runs/QARC-NEXT-059/dedup.json)和[专用数据核验](runs/QARC-NEXT-059/tasks.py)。

【部分解决】按 [V4](https://storage.googleapis.com/openimages/web/download_v4.html)、[V5](https://storage.googleapis.com/openimages/web/download_v5.html)、[V6](https://storage.googleapis.com/openimages/web/download_v6.html)、[V7](https://storage.googleapis.com/openimages/web/download_v7.html) 官方验证表逐图逐 MID 核对。V6 的验证图像级人工标注、框与实例掩码沿用 V5 文件，本轮另取 V6 关系表和类名字典，不能把 V6 当独立投票。图中不存在某个点标签不能证明整图没有该类。Open Images 此处取得的是实例标注，未找到相应验证图像覆盖所有概念的独立稠密语义真值。COCO 的 13 张图均连接到 LVIS v1 验证集，与 COCO 2017 实例和 COCO-Stuff 164K 像素原标注逐项复核。超类没有直接像素编号，不能按缺少像素断言不存在。仅对等义且可核对的 LVIS 叶类接受显式信号。[Localized Narratives](https://google.github.io/localized-narratives/) 及 COCO 描述覆盖各任务，8 项提及目标词。描述、[旧 VQA 检查](runs/QARC-NEXT-049/source-results.json)、关系端点和点投票是辅助线索，不做正式投票。数据源摘要见[回执](runs/QARC-NEXT-059/recovery.json)、[下载记录](runs/QARC-NEXT-059/fetch.jsonl)。首次误用主 URL 字典获取补充表，保留[失败回执](runs/QARC-NEXT-059/recovery-first.err)，已改为核实辅助源并重新运行。

【需要人工判断】[逐项证据](runs/QARC-NEXT-059/evidence.csv)显示原基准新增直接二值为 0。按互斥分类，333 项未标注，14 项只有下位类推出的祖先证据，4 项有点或叙述线索仍不可判，21 项有同名同 MID 的跨版直接信号（14 正、7 负），另 1 项 Ball 在 V7 加入 Object 限定，暂列歧义。核对标注内部同一概念和可达父阴子阳，未在本批目标位置发现可判定的同版冲突。缺标不证明无冲突。原报告中的标签版本差异针对其他分母，不能外推至本批。

【替代方案】[独立行扫描](runs/QARC-NEXT-059/check.py)与原逐图索引一致。按[敏感性表](runs/QARC-NEXT-059/sensitivity.csv)，若仅在辅助研究采用 V5 与 V7 信号同号、同名且排除描绘标志的 18 项，合并待核从 343 项变 325 项，主比较从 341 变 323 项，主差范围由 [−0.26385, 0.23324] 变为 [−0.25073, 0.22012]。若接受全部 21 项，主差范围为 [−0.24927, 0.21720]。两种口径均不能确定方向。它们只补缺失位，固定其他已知位，不能解释成完整切换标签版本。实际盲核保留全部 373 项，未依据算法偏好挑选任务。

【已解决】为较小的 OI 原图检查官方较大副本。141 张图取得可辅助观察的版本，覆盖 251 项，原图始终保留。按两边更大、长宽比误差不超过 1.5%、64×64 RGB 平均绝对误差不超过 7 筛查。初次[一张被隔离](runs/QARC-NEXT-059/quality.csv)，在四种直角方向中仅转 90 度通过，误差从 33.28 降至 0.88。只在窗口内转向，[核对结果](runs/QARC-NEXT-059/orientation.json)及[总清单](runs/QARC-NEXT-059/quality-final.csv)不改变原文件。上述筛查并不保证所有小物体都能辨认。

【需要人工判断】[138 项中文工作释义](runs/QARC-NEXT-059/glossary.csv)逐项对照官方名称和上下位边，列出正反例。10 项有版本改名，另 40 项优先复查范围或可辨性。Horn 后版明确为 French horn，Lifejacket 后版变为更宽的 Personal flotation device，Football 位于 Ball 下且 Rugby ball 另列，不能只凭语义把它固定翻译成某一球种。[重点清单](runs/QARC-NEXT-059/priority-glossary.csv)。这些是中文操作建议，不是官方中文定义，仍需人工确认，尤其描绘、同物异名与生物物种边界。

【已解决】[独立盲核工具](runs/QARC-NEXT-059/tool/操作说明.md)使用新库，五类选择、分席恢复、双人判断和独立裁决。按 [工具实测](runs/QARC-NEXT-059/tool.log)读取 354 个原图或辅助文件，隐藏窗口登入和显示切换通过。用隔离虚构界面记录测试锁票和裁决，独立比较历史 50 个条件及自然组 3 个条件的空票区间，见[回归记录](runs/QARC-NEXT-059/regression.log)。未产生正式人工票。历史精确规则减最大违规与自然组三种规则减精确规则的符号、分母分别保留，不跨组汇总。

在旧环境副本的 059 目录下按顺序用 Python 3.12 执行 fetch.py、tasks.py、recovery.py、check.py、gloss.py、prepare.py、test_tool.py，再执行 tool/Start.ps1 Verify。使用 -I -B -X utf8，依赖本地旧数据盘、Pillow、NumPy 和旧版 ijson。核验用的原始文件及任务连接只存本地，发放前冻结指导语。重新准备须在副本中完成，不覆盖已开票的库。