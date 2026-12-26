# 续作复现

Windows PowerShell 7，现有 Python 3.12、NumPy、SciPy 和 TensorFlow CPU 2.20.0。Pdftotext 用 TeX Live 版本。四个脚本的本地权重、图像、元数据、缓存、源网页和 ZIP 目录留在 E 盘。复现依赖均来自 NEXT-009、NEXT-005、NEXT-004 及官方发布。网络错误按各工具返回，缺少可验证输入时不继续相关步骤。

从仓库根目录运行。用新的缓存文件时保留上一轮原始资产。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$a = 'E:/QARC-Research-Assets'
$d = 'runs/QARC-NEXT-009-followup'
$out = "$d/evidence"
$local = "$a/QARC-NEXT-009-followup"
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$tf = "$a/QARC-NEXT-009/tf-env/Scripts/python.exe"
New-Item -ItemType Directory -Force $local,$out | Out-Null
& $tf -B -X utf8 "$d/vision.py" --assets $a --out $out --export-logits
& $py -B -X utf8 "$d/vision.py" --assets $a --out $out
$as = 'https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv'
foreach ($split in 'balanced_train','unbalanced_train') {
    $file = "${split}_segments.csv"
    curl.exe --fail --location --silent --show-error "$as/$file" -o "$local/$file"
}
$ast = 'https://raw.githubusercontent.com/YuanGongND/ast/31088be8a3f6ef96416145c4b8d43c81f99eba7a'
curl.exe -fLsS "$ast/README.md" -o "$local/ast-release.md"
curl.exe -fLsS "$ast/egs/audioset/data/sanity_check/our_as_eval_id.csv" -o "$local/ast-author-eval-ids.csv"
& $py -B -X utf8 "$d/audio.py" --assets $a --out $out
$medical = 'https://bimcv.cipf.es/bimcv-projects/padchest'
$cx = 'https://raw.githubusercontent.com/rajpurkarlab/CheXzero/5c341db0fe0db2f663a2c136c7120a8b303f1d11'
curl.exe -fLsS "$medical/" -o "$local/padchest-source.html"
curl.exe -fLsS "$medical/padchest-dataset-research-use-agreement/" -o "$local/padchest-agreement.html"
curl.exe -fLsS 'https://arxiv.org/pdf/1901.07441v1' -o "$local/padchest-1901.07441v1.pdf"
curl.exe -fLsS "$cx/README.md" -o "$local/chexzero-readme.md"
curl.exe -fLsS "$cx/notebooks/zero_shot.ipynb" -o "$local/chexzero-zero-shot.ipynb"
& $py -B -X utf8 "$d/padchest.py" --assets $a --out $out
& $py -B -X utf8 "$d/verify.py" --assets $a --out $out
```

监督 logits 由官方 MetaGraph 跑 100 张已接触的旧验证图。源缓存按 NEXT-009 SHA-256 校验。音频脚本只接受官方 ZIP 中央目录的 206 片段，读取元数据和标注文本。PadChest 脚本只读公开论文与网页，核对源文档页号及缩进。所有新代码执行范围内均未打开 NEXT-007 正式测试集。 [源回执与日志](README.md)
