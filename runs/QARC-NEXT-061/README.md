# NEXT-061 复现

离线小包使用 Python 3.12 标准库。保留阶段目录相对路径，在独立仓库根目录执行。首条依赖 053/audio/singapore.json.gz 与 061 的 sensors.csv、times.csv、concentration.json。第二条只读本目录的 avian-lock.json、avian-admission.json、avian-scores.gz、avian-summary.json 和 avian-sites.csv。离线回放从分数开始，不含训练媒体，也不是外部签核。

~~~powershell
python -I -B runs/QARC-NEXT-061/portable.py
python -I -B runs/QARC-NEXT-061/avian_audit.py --check
~~~

研究端全重建需 Python 3.12、NumPy、SciPy、SoundFile 0.13.1、curl、约 8 GiB 可用空间，并保留 004、010、036、037、053 和 050 使用的本地去重参照、SINGA:PURA 官方分片及旧轴名。设置环境变量 QARC_ASSETS 指向研究资产根目录，默认 E:/QARC-Research-Assets。请在独立副本操作，先保留已有回执；脚本会拒绝以不一致的结果替换已保存的鸟声主输出。无需额外下载已验分片。无需接触冻结测试集。

~~~powershell
$A='E:/QARC-Research-Assets'
$env:QARC_ASSETS=$A
$P="$A/QARC-NEXT-011/venv/Scripts/python.exe"
$H='runs/QARC-NEXT-061'
& $P -I -B "$H/get.py" "$A/QARC-056-065/audio"
& $P -I -B "$H/preregister.py"
& $P -I -B "$H/versions.py" --check
& $P -I -B "$H/data_audit.py" --check
& $P -I -B "$H/devices.py" --check
& $P -I -B "$H/continuity.py" --check
& $P -I -B "$H/taxonomy.py" --check
& $P -I -B "$H/acoustics.py" --check
& $P -I -B "$H/avian.py"
& $P -I -B "$H/avian_audit.py" --check
~~~

下载用已发布的持久记录和 MD5，curl 断点续传。avian.py 按站点缓存特征，缓存名包含程序及方案摘要，按 ZIP 成员摘要核对。用 --wait 可等待当前媒体下载完成后再做摘要核验。音频原件、地理位置、真实设备或站点映射均留本地。脚本遇摘要异常、跨源重复或缺站时应停下检查，禁止按事件临时改抽样。旧资料中 SG 指新加坡，NY 指纽约，FSD 指以 AudioSet 为本体的 FSD50K。此处 WA 是美西整个三州项目的简写。跨站率不能把每窗当独立样本。

## 归属与许可

- 音频比较沿用 [053 许可声明](../QARC-NEXT-053/audio/operations.md)。Kenneth Ooi 等作者发布的 [SINGA:PURA v1.0a](https://zenodo.org/records/5645825) 依作者 Readme.md 使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。本目录对应的脱敏设备汇总、时间聚集和波形比较以相同许可发布，变换含分组、时间差、相似度及统计区间。SONYC-UST 使用 [Cartwright 等人 v2.3.0](https://zenodo.org/records/3966543)，CC BY 4.0。
- Matthew J. Weldy、Tom Denton、Abram B. Fleishman、Jaclyn Tolchin、Matthew Mckown、Robert S. Spaan、Zachary J. Ruff、Julianna M. A. Jenkins、Matthew G. Betts、Damon B. Lesmeister 的 [Audio tagging of avian dawn chorus recordings in California, Oregon, and Washington](https://doi.org/10.5281/zenodo.8047850) 和[新版](https://doi.org/10.5281/zenodo.10895837)适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本轮对标注字典与分组做筛选、特征提取和建模，发布脱敏的派生分数和核验结果。
