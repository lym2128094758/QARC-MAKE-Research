# NEXT-117 独立视觉队列

已从 Open Images V4 validation 官方元数据冻结 512 个新候选，按 `NEXT117:oi:<ImageID>` SHA256 排序。所有记录状态为 `frozen_unscored`。数据集为 validation，未读取 test，未下载媒体，未运行模型，未用结果筛选。

锁定文件 `visual-lock.json` 包含元数据 SHA256、ID 集合 SHA256、093 保留计数和禁用重拟合标志。待负责人确认评分阶段后，使用 `acquire117.py` 获取媒体并独立记录下载哈希。
