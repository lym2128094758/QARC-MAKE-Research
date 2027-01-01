# NEXT-117 独立视觉确认队列

本阶段从 Open Images V4 validation 官方元数据冻结 512 个候选，先排除历史资产和 NEXT-093。排除审计读取 13,128 个历史计划 ID、384 个 NEXT-093 ID、3,000 个 same-id 文件及 overlap.csv 中 12 个官方分数矩阵，共 20,255 个唯一 ID，详细见 `exclusion-audit.json`。

随后根据独立媒体 dHash 审计发现原始 rank=328 (`f07dca6e2211d9c7`) 与历史媒体距离为 0，按预注册规则排除，最终有效队列为 511 张。原始512队列保留为 `visual-queue-raw512.csv`，排除证据见 `visual-exclusion-328.json` 和 `../QARC-NEXT-119/dedup.csv`。

511 张有效图像已使用与 NEXT-093 相同的 OpenAI CLIP ViT-B/32 FP32、固定 NEXT-038 校准和 old601 图结构完成推理。模型分数保存为 `visual.json.gz`，没有重新拟合校准，没有读取 Open Images test。

推理命令：
```powershell
E:/QARC-Research-Assets/public-rebuild-v1/.venv/Scripts/python.exe -B runs/QARC-NEXT-117/infer117.py
```

推理输出只含派生分数和结构，不包含原始媒体。
