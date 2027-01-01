# 历史条件复查

942 个匿名模型向量，每个 k=5、6 和预算 0…3，共 7,536 个条件，其中 2,881 个多解。它们来自历史筛选，不能外推总体频率。[逐条件](conditions.csv)按 ref、k、b 索引，[分组](groups.csv)保留不同单位。[study.py](study.py)用 23 个约简结构的证书复用同构计算。掩码 1 为撤回，真值 1 为保留，故相等位计损失。

删除所有动作共有的位置可用于部分固定询问计算，但隐藏均匀询问仍在全部 k 个位置抽取，回答分支能共享策略。先约简再加权的 deprecated_reduction 仅供追踪。以 η=0.10 完整重算 random_hidden，和旧值相差超过 1e−8 的行由 096 验收程序统计。公开均匀查询 random_public 允许对手获知位置。强制隐藏查询和不问的较小风险 forced_or_stop01 只表达二选一，允许隐式混合的完整问题见 [091](../QARC-NEXT-091/README.md)。

复算时在副本中运行 python -B runs/QARC-NEXT-092/study.py。随后运行 090 的 exact.py 和 limit.py --check。新探索队列上的约简失效见 [093](../QARC-NEXT-093/README.md)，不能当作又一批历史样本。
