# NEXT-082　国际文献核验和第一轮否证

**结论。** 优先放弃将「信息有时完全无用」「存在误判率分界」「随机化可用边际求解」「双预言机能产生上下界」表述为独立创新。应验证的是具体层级权限能形成什么动作族，这些族何时达到哪一种分界，以及如何在不列出动作族时求出最坏响应。

[18 份题录、原文状态和定位](literature.csv) · [方法对照](matrix.csv) · [二次审查](../QARC-NEXT-095/README.md) · [上一轮检索](../QARC-NEXT-067/literature.csv)

## 路线与可重复检索

本轮用公开网页检索原文、出版页和引文线索。以底层概念检索后，在同一论文内对照定义、命题、证明或算法。原文页按链接 PDF 从 1 计，作者稿和期刊页码不混用。发现相近论文按是否可直接推出主张分级。并未在每家付费数据库完成穷尽式筛查。下列为实际查询词组的简化记录，每组可组合复搜。

|检索词|读到的关键对照|判断|
|---|---|---|
|hierarchical multi-label classification, consistency DAG, L0 isotonic regression violating pairs|GL、ST|对子孙取最大与违规反链都有先例。撤回后区间和可完全编辑两种角色需要另证。|
|randomized minmax regret combinatorial optimization interval, double oracle|MJ、GS|盒成本边际压缩和双边生成已知。|
|fractional perfect b-matching polytope, uniform minimax Hamming hypergraph Johnson equalizer|BE 及历史 067 的 BE、DW、BH|二元边支撑有专门多面体理论。没有把所有等重族视作拟阵基。|
|bounded treewidth CSP, constrained vertex cover bipartite, database cardinality repairs maximum independent set|LB，另有[受限点覆盖](https://www.sciencedirect.com/science/article/pii/S0022000003001533)题录线索|角色表示属于有限状态约束优化。没有从相邻问题直接继承困难性。|
|minimax regret worthless information primary acts, noisy binary signal least favorable prior|S、P、CLL|博弈信息失效和信号质量对抗早有研究。|
|robust active preference elicitation, decision-dependent information discovery, adaptive submodularity|VE、VD、GK|询问后行动已有一般建模。先验期望下的近似保证不移植。|
|partial abstention Hamming, defer expert, missing labels unbiased propensity|NH、MS、SB|弃权、转交、撤回及缺失标签需区分。|
|第二轮 common optimal action posterior zero value, information payoff beliefs convex, decision signal threshold|DG、R|直接命中固定先验共用最优行动等价，触发降级。|

前后向追踪。由 [Sadler 工作稿](https://archive.nyu.edu/bitstream/2451/31541/5/Minimax%20and%20Information.pdf#page=6) §2–3 逆查 [Parmigiani 1992](https://doi.org/10.1007/BF00133643) 和 Savage 1954 p.170。前者仅核题录，后者仅核转述。通过 [RePEc 出版索引](https://ideas.repec.org/a/kap/theord/v78y2015i4p575-586.html) 和题名加 cited by 搜索后续线索，未把站内相关推荐视为引用关系。由 [Mastin 等定理4](https://arxiv.org/pdf/1401.7043#page=15) 正向追到 [Gilbert 与 Spanjaard 算法1](https://arxiv.org/pdf/1602.01764#page=12)，再从后者反查其引介的 McMahan 等 2003 双预言机。由 [Rauh 等定理1](https://arxiv.org/pdf/1701.07602#page=2) 逆查 [Blackwell 1953](https://doi.org/10.1214/aoms/1177729032)。未直接核读付费原刊的条目不作为独立判等依据。

## 否证一　25% 本身不是新现象

Sadler 工作稿 p.3 使用对称误判，pp.6–7 命题 1 在某个均衡自然策略的支撑上信号同分布时推出零价值。逆命题限制为两个初始行动。p.7 末的三行动例正好揭示了额外行动对信息的屏蔽作用。该作者稿直连未成功，实际核读的是搜索引擎按原页索引的正文。期刊版见 [DOI](https://doi.org/10.1007/s11238-014-9442-3)。

**本轮对照推导。** 两个状态可选猜 0、猜 1 或保守动作。猜对损失为 0，猜错为 $d\ge 2$，保守动作恒损 1。每列最小损失为 0，故这里损失等于后悔。取等概率状态作对偶下界。对称翻转概率 $\eta$ 下，给定回答猜更可能的一侧错误率为 $e=\min(\eta,1-\eta)$。后验最小风险为 $\min(de,1)$。依回答猜或一律保守的规则在两个状态上恰取该值，给出相同上界。无查询时等先验下界与恒保守上界均为 1。故在 $[0,1/2]$ 的精确失效点为 $1/d$。原例对应 $d=10$，改作 $d=4$ 即得 $1/4$。**改参数及公式是本次推导，不归给原作者。** 原表没有九个等基数动作及完整六位真值，该推导无法直接证明 050-96 曲线。

[有理数程序](compare.py) 穷举九个条件规则，用等先验下界而非参数拟合。两组各 1,001 个网格点全部相符，见[明细](control.csv)和[回执](control.log)。连续区间由上面证明覆盖，网格只检查实现。在本目录运行 python -B compare.py --check 。

## 否证二　共用行动的一般判据已有直接理论来源

[De Lara 与 Gossner 作者稿](https://gossner.me/assets/papers/payoffs-beliefs-duality-and-the-value-of-information.pdf#page=5) pp.4–5，命题 3.1 式 (3.2a–b) 刻画**固定先验**的零价值。已存在一个先验最优行动在几乎全部后验上仍最优，就等价于全部先验最优行动在这些后验上均保留。对有限后悔表 $D_{ya}$ 用收益 $-D_{ya}$，令
$$
b(q)=\min_a\sum_y q_yD_{ya},\qquad
b_K(q)=\sum_z\min_a\sum_y q_yK(z\mid y)D_{ya}.
$$
有限零和极小极大及紧性给出 $\max_q b_K(q)\le\max_q b(q)$。若相等，取左式极大点便同时取到右式，且该点的两个包络相等。反之，若存在一个无信息最坏先验满足固定先验零价值条件，等号即成立。零概率信号项恒为零。若先验有零坐标，可以先限制在其支撑上。**存在一个**这样的先验就足够。不能仅检查求解器任选的一个先验便宣告严格改善。此系已有命题和极小极大的直接组合。

对给定信道、给定无信息值，用 $q\ge0,\sum q=1$ 及 $t_z\le\sum_yq_yK(z\mid y)D_{ya}$（对所有行动）、$\sum_z t_z\ge R_0$ 即可检验零价值。误差率同时作为变量时会出现 $\eta q_y$，不能把联合求临界值直接称为线性规划。二分须有单调性和区间证书，精确断点仍需独立推导。

## 否证三　通用算法外壳

同基数动作下，给每个位置成本加同一常数不影响后悔。完整二元真值可在比较者固定后逐位选择端点，因此可落到 MJ 的区间场景。其名义问题须能处理任意线性权重，只有最少撤回数量的求解器不够。GS 的双方响应给有限停止与上下界，但不保证实际迭代多项式。若本项目的三角色约束化简与前沿定价有效，差异须落在该特定名义问题、可核验的投影及其参数复杂度上。历史 [074](../QARC-NEXT-074/README.md) 已讨论了不对称代价，不计入本轮首次发现。
