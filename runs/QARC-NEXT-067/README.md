# NEXT-067　什么已有理论可以直接复用

【研究限制】这是探索性文献核对和反例检验，未做系统综述或优先权认定。查找时间为本机 2026-12-28。数据库的年份用所列版本首年，arXiv 版与期刊版页码可能不同，书籍采用出版年。[23 条文献记录](literature.csv)按原任务书的 35 个检索方向交叉索引，[21 项主张对照](matrix.csv)按要验证的命题分类。一篇文献可能只完全覆盖某个子问题。A 为该子问题等价，B 为更一般结果直接推出，C 为特殊情况，D 为方法迁移，E 为已检文献中未定位同题结果，F 为证据不足。E 不构成原创性证明。

## 直接影响后续工作的结果

【已有文献定理】[Mastin、Jaillet、Chin](https://arxiv.org/pdf/1401.7043#page=14) 的引理 5–6 和定理 4–5 给出区间成本的边际表示及多项式可解条件。使用撤回指示 x，对每个坐标的损失为 β(1−y)+[αy−β(1−y)]x。前项在同场景的事后差中消去。若任意二元真值都可行，则对任一边际 a、任一比较动作 t，独立选择系数区间 [−βᵢ,αᵢ] 的端点即可，得到

$$
\max_t \left(\sum_{i:t_i=0}\alpha_i a_i +\sum_{i:t_i=1}\beta_i(1-a_i)\right).
$$

【已有定理直接推论】已知的真值使相应系数区间退化为单点。已知同基数且每处同质时，两项中的无权和相等，故乘汉明距离的系数是 (α+β)/2，原口径如按查询平均还须除以 k。删去固定位置不改 k。真值有层级限制时不能逐位各取最坏端点。对手若观察抽样，最坏期望的顺序改为先对每个行动分别选场景，再按策略平均，最优可取纯策略。即使只有两个单点，单位代价下隐藏行动的值为 1，暴露行动的值已是 2。

【已有文献定理】[Karlin 与 Peres，命题 2.5.3](https://homes.cs.washington.edu/~karlin/GameTheoryBook.pdf#page=53) 的两个最佳反应条件直接给出一般均匀判据。把行方收益取作 B，行方所有行概率为正，因此列策略 q 必须使每行等值，且 q 只能在均匀行策略的最差列上取正。反向代入即为鞍点。这里没有要求 q 也均匀。相应的有限距离博弈值还可以用 [Farkas 与 Révész，命题 1.10 和定理 2.6](https://arxiv.org/pdf/math/0503427#page=4) 的平均势区间描述。该定义取凸包后形成区间，不能理解为一定有某个离散行动恰好达到所有距离的平均。

【已有文献定理】[Behrend，定理 3 和 6](https://arxiv.org/pdf/1301.7356#page=13) 已给出给定顶点需求的匹配可行性。指定非负需求 b 后，一般图的条件可重述为每个独立集 I 都满足 b(I)≤b(N(I))。取原定理分割中的第三部分为 I，第一部分为 N(I) 即得必要性。反过来，任一合规分割中的第三部分为独立集且邻点包含在第一部分，非负性给出原不等式。QARC 须在原动作图上由等化式推出需求，再在最小 S 子图上验证。只在原图检查可能接受没有合法对手支撑的解。仅调用匹配、列生成或双预言机的实现不构成新的算法原理，参见 [Gilbert 与 Spanjaard，命题 1、算法 1](https://arxiv.org/pdf/1602.01764#page=12)。

## 两种容易混淆的几何量

【已有文献定理】[Doust 与 Wolf，定理 3.1、4.3、5.1](https://arxiv.org/pdf/2109.07052#page=9) 研究汉明立方体上总质量为 1 的**有符号**测度。等势测度的仿射重心是立方体中心在动作仿射包上的投影。等重时所有动作差均与全一向量正交，投影立方体中心和投影原点得到同一点 z。若 q 满足等化，则 Xᵀq 属于仿射包且正交于所有动作差，故必为 z。反向若 z 可由最小 S 动作作凸组合，该组合给出可行对手。因此均匀最优时对手的边际唯一，即使动作上的概率未必唯一。没有非负性与支撑约束，单纯投影不足以给出策略。

【数学反例】按 12、13、14、15、23 排列动作。向量 (−1,−1,2,2,3)/5 使距离势恒为 12/5，却带有负质量。最小化距离方 p=(1,1,0,0,0)/2 的每列期望为 (1,1,2,2,2)，最大化方 q=(0,0,1,1,2)/4 的每行期望为 (2,2,5/2,5/2,2)。两界在 2 合拢。即使有符号测度使所有动作无差异，也可能高估所需的概率博弈值。

【数学反例】[Alon、Bukh 与 Polyanskiy，引理 5](https://arxiv.org/pdf/1710.10663#page=5) 的连续中心可走遍立方体，QARC 的中心只能在可行动作凸包内。取三个单点，中心 a 到三个动作的平均未归一化距离是 1+Σaᵢ/3。立方体原点实现最小最大半径 1，动作凸包中坐标和为 1，均匀中心实现 4/3。该放宽可能低估风险。这两个反例均为数学构造，不计为真实数据样本。

## 检索与引用追踪

以 arXiv、可访问作者全文、Dagstuhl 会议原文、OpenAlex 引文索引和 Crossref 题录交叉查找。检索词包括 randomized minmax regret、double oracle interval data、fractional perfect b-matching、uniform strategies equalizing payoffs、fractionally balanced hypergraphs、rendezvous numbers、maximal measures Hamming cube、fractional radius、fair integer programming、minimum correction subsets、preference elicitation 等。对同一术语优先核对行动域、中心域、对手信息和等号条件。35 个方向为主题索引，未声称逐一穷尽全部论文。

- [MJ 参考文献 15–16](https://arxiv.org/pdf/1401.7043#page=24) 指向 Carathéodory 凸组合界和 Grötschel–Lovász–Schrijver 优化分离等价。后者另有[勘误](https://doi.org/10.1007/BF02579139)。[BE 参考文献 7–9](https://arxiv.org/pdf/1301.7356#page=36) 指向 Brualdi 的非负矩阵及对称矩阵工作。这些基础原著未全面逐页复核，具体使用以两篇主文已核对的命题为限。
- 用 [MJ 后引](https://api.openalex.org/works?filter=cites:W2153675120&sort=publication_date:desc&per_page=10) 与 [BE 后引](https://api.openalex.org/works?filter=cites:W2102913539&sort=publication_date:desc&per_page=10) 各取最近 10 条候选。索引会变，未按题名计覆盖。前者核对 [Guan 与 Mišić 的引述和定理 1](https://arxiv.org/pdf/2306.09659#page=14)，后者核对 [Chan 与 Xue 的定理 2 和参考文献 6](https://drops.dagstuhl.de/storage/00lipics/lipics-vol325-itcs2025/LIPIcs.ITCS.2025.35/LIPIcs.ITCS.2025.35.pdf#page=21)。前者用凸定价域和凹收益消去随机化优势，后者处理二部细分散度。均不能推出五位必要性。
- 近年还有 [Demeulemeester 等，定义 1 和 3](https://arxiv.org/pdf/2306.13383#page=12) 的最优解抽签。求一个最优解、求给定权重的最佳解、计算全部不同最优撤回集合的均匀边际是三个不同任务。允许多个编辑见证的实现必须先按撤回投影去重，不能直接按所有整数规划解等概率抽取。
- 【尚未解决】未在已核读材料中找到五位四类和六位边界的同题原文。两者可能只是经典工具的短推论。后续优先检查非负等势测度、图上最小度边支撑和真实层级对动作族的可实现限制。真正能免枚举的方法须同时解决投影计数及线性优化。

## 复核

仓库根运行 `python -I runs/QARC-NEXT-067/check.py`。标准库读取两表，验证索引和引用关系，以有理数验证两个分界实例。见 [check.json](check.json)，文件哈希统一按 LF 计算。[sources.json](sources.json) 记录 21 份公开 PDF 的字节哈希、页面数和实际下载状态，2 条仅题录。仅将正文用于阅读与核对，未再分发原文。下载成功不能代表逐页精读，具体阅读范围在各记录列明。可选联网复查命令 `python runs/QARC-NEXT-067/fetch.py`，本次用 Python 3.14.5、requests 2.32.5、pypdf 7.2.0。首次误用隔离模式运行联网脚本，用户环境依赖不可见，报 ModuleNotFoundError: requests。改为使用已安装依赖后 21 个入口均返回 HTTP 200。联网脚本不参与离线验算。
