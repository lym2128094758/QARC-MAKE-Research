# NEXT-010 复现与归档

使用 Windows、PowerShell 7、Python 3.12、NumPy、SciPy、本地 PyTorch 2.9.1/cu128 与 TensorFlow CPU 2.20。定位独立研究仓库根目录。所有已有媒体和权重继续留在 E 盘。运行必要的正式配置均已提交并核验 SHA。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$a = 'E:/QARC-Research-Assets'
$d = 'runs/QARC-NEXT-010'
$out = "$a/QARC-NEXT-010"
$pub = "$d/evidence"
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$tf = "$a/QARC-NEXT-009/tf-env/Scripts/python.exe"
$visual = '4e4fe24dbb3c9fdd90a748e70464107a96ff5c56'
$secondary = '98992d5e425eeaa6d55f7d99ae9d3ceb39562148'
$withdraw = '51268850a31df53243f73ffda54d9628434f1aaf'
$dedup = 'df955672996305342b9f1f45b6cdc81ddb2779e8'
$audio = '9f38a84897e280ed20c0e79efd123ed13784bc50'
New-Item -ItemType Directory -Force $out,$pub | Out-Null

# Existing model and COCO assets remain in their original locations.
& $tf -B -X utf8 "$d/resnet.py" --assets $a --out $out
& $py -B -X utf8 "$d/coco_scores.py" --assets $a --out $out --freeze $visual
& $py -B -X utf8 "$d/visual.py" --assets $a --out $out --freeze $visual --lanes old601:siglip common:oidv2 common:vit common:siglip coco:vit coco:rn50 coco:siglip
foreach ($mode in 'anti4','l1','ablation') {
    & $py -B -X utf8 "$d/secondary.py" --assets $a --out $out --freeze $secondary --mode $mode
}
& $py -B -X utf8 "$d/withdraw_fit.py" --assets $a --out $out --published $pub --freeze $withdraw
& $py -B -X utf8 "$d/m6.py" --assets $a --out $out --freeze $secondary --device cuda

# Opt-in to eligible CC0 publisher ranges only. SHA validation and cached acquisition are built in.
& $py -B -X utf8 "$d/audio_media.py" --assets $a --out $out --freeze $visual --limit 220
$env:OPENBLAS_NUM_THREADS = '2'
& $py -B -X utf8 "$d/audio_admit.py" --assets $a --out $out --freeze $dedup
& $py -B -X utf8 "$d/audio_score.py" --assets $a --out $out --published $pub --freeze $audio --device cpu
& $py -B -X utf8 "$d/publish.py" --assets $a --out $pub
& $py -B -X utf8 "$d/finalize.py" --local $out --out $pub
$env:PYTHONPATH = "$a/QARC-NEXT-003/packages"
& $py -B -X utf8 "$d/plot.py" --evidence $pub --out "$d/figures"
```

新矩阵用首批 100 图和后续 200 图分片。模型权重、源图、完整原始 logits、录音和本机拟合清单均留本地。公开的 gzip 为逐行数值记录，可用 Python gzip 读出拼接成员。公共 ImageID/Sound ID 及散列用于对照，不包含原始图像、音频或上传者名称。音频拟合输入和官方权重的哈希见冻结配置与回执。断点恢复依赖对应 JSON SHA-256，不混用不同数据或范围。下载拒绝、传输损坏及代码首次失败均保留在日志中。 [执行报告](README.md)
