# NEXT-009 运行与复验

## 环境与资产

Windows、PowerShell 7、Ryzen 9 7845HX（12 核 24 线程）、15.21 GiB 可见物理内存总量。RTX 4070 Laptop 为 8,188 MiB，开始时约有 6,371 MiB 空闲。E 盘开始约余 49.35 GiB。TensorFlow 官方 V2 静态图在单独 Python 3.12.14 环境使用 CPU，最多 4 个算子内线程及 2 个算子间线程，保留原上游 JPEG 预处理。机制复算用本机现有 NumPy、SciPy；图使用 NEXT-003 已安装 matplotlib 3.11.2。此次模型和机制运行均不依赖 GPU。

| 实际执行 | 时间与规模 |
|---|---|
| TensorFlow MetaGraph 前向 | CPU 推理 7.59 秒，含装载等完整计时 17.28 秒。100 张图，5000 输出。 |
| V2 训练来源匹配 | CPU 41.19 秒，扫描 9,011,219 行，只读取 V2 训练元数据成员。 |
| 表 2 和表 5 复算 | CPU 12.34 秒，包括 SHA-256 校验、300 个联合和 1,200 个 singleton 全图 LP 参照、18,000 个归档投影状态重核。 |
| 数据新增 | 官方监督权重约 194 MB，V2 图像 ID/来源元数据约 1.04 GB，未使用镜像权重约 201 MB，另有隔离运行时与必要解包。没有下载新图像或音频。新 100 图分数 NPZ 留本机。 |

总计仅列各脚本测量时段，资源字段与每次计算的并行度可不同。GPU 未用于实验。未测进程全程峰值 RAM。原作者 torch 2.6.0+cu124 环境是冻结结果的记录，此工位其他轨为 torch 2.9.1+cu128。完整 v2 锁定仍需记录最终使用的统一配置。 [机器回执](evidence/A0.json) · [监督视觉](evidence/supervised-forward.json) · [日志](logs/)

## 复现命令

从独立仓库根目录运行。已有真实资产和历史哈希无需下载。官方 test 路径不出现在以下命令中。

```powershell
$asset = 'E:/QARC-Research-Assets'
$run = 'runs/QARC-NEXT-009'
$out = "$run/evidence"
$upstream = 'E:/QCRA/.qarc_remote_review'
$py = "$asset/public-rebuild-v1/.venv/Scripts/python.exe"
& $py -B -X utf8 "$run/snapshot.py" --assets $asset --upstream $upstream --out $out
& $py -B -X utf8 "$run/domain_audit.py" --assets $asset --out $out
& $py -B -X utf8 "$run/reanalyse.py" --assets $asset --out $out
& $py -B -X utf8 "$run/comparison.py" --out $out
& $py -B -X utf8 "$run/coverage.py" --out $out
```

如需独立复现监督视觉，使用发布方的图与 5,000 类顺序，存入隔离资产目录。训练重叠审计可读取官方 V2 训练来源元数据；其余成员不解包。镜像筛查为可选，使用 003 现有 PyTorch 环境中的受限反序列化。所有会读取的模型候选和大文件均有明确路径。

```powershell
$target = "$asset/QARC-NEXT-009"
$oid = 'https://storage.googleapis.com/openimages/2017_07'
New-Item -ItemType Directory -Force $target | Out-Null
curl.exe -fLSs "$oid/classes-trainable.txt" -o "$target/oidv2-mids.txt"
curl.exe -fLSs "$oid/oidv2-resnet_v1_101.ckpt.tar.gz" -o "$target/oidv2-resnet_v1_101.ckpt.tar.gz"
curl.exe -fLSs "$oid/images_2017_07.tar.gz" -o "$target/oidv2-images.tar.gz"
& $py -m venv "$target/tf-env"
$tf = "$target/tf-env/Scripts/python.exe"
& $tf -m pip install --index-url https://pypi.org/simple 'tensorflow-cpu==2.20.0'
& $tf -B -X utf8 "$run/model_probe.py" --assets $asset --out $out
& $py -B -X utf8 "$run/train_overlap.py" --assets $asset --out $out
$env:PYTHONPATH = "$asset/QARC-NEXT-003/packages"
& $py -B -X utf8 "$run/figures.py" --evidence $out --out "$run/figures"
& $py -B -X utf8 "$run/verify_delivery.py" --out $out
```

官方 train 元数据以本次发布方 HTTP MD5 和 SHA-256 双重入账。三个候选来源可由官方链接和复现日志核对。原始图像、音频、权重及训练元数据不进入 Git。 [模型发布说明](https://storage.googleapis.com/openimages/2017_07/oidv2-resnet_v1_101.readme.txt) · [上游官方分类调用](https://github.com/openimages/dataset/blob/077282972acd0ad8628f1526760ad239a38a8a97/tools/classify_oidv2.py) · [原始档案完整性](evidence/A0.json)
