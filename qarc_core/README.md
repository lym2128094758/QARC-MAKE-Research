# 完整系统架构及使用说明

在仓库根目录运行。CLI 与网页默认采用 up，可切换 selective。默认值依据开发结果选定，确认比较仍按冻结的 selective 对 up。权重由使用者在本机持有，设置 QARC_ASSETS 为数据根。已有 public-rebuild-v1/openai-clip 和 weights/ViT-B-32.pt 可以直接复用。

~~~powershell
python -m pip install numpy scipy pillow
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
python -B -m qarc_core.prepare
python -B -m qarc_core.ui
python -B -m qarc_core photo.jpg output.json --mode selective --budget 8
python -B -m qarc_core photos results --resume
python -B -m qarc_core runs/QARC-NEXT-093/visual.json.gz replay.json --mode up
~~~

Python 3.12 用于图片，网页仅绑定 127.0.0.1，Ctrl+C 关闭。修改参数后重新点击检查。支持本地 JSON 配置键 mode、budget，通过 --config 指定。NPZ 输入为单位区间 scores 和整型 edges，或与 axis.json 完全一致的 mids。整数历史文件用 s 字段。文件夹逐图保存，失败写 ERROR，单图异常非零退出。网页按 SHA 查询 093 的已核标签，始终在推理后关联，用户自有图片显示未知。仅提供一个可交互的本地模型，其他骨干通过缓存对照。风险参数只适用于训练轴。网页和 CLI 不提供历史连续撤回求解，使用 102 的独立轨道。

[视觉模块](../qarc_core/vision.py) · [命令行](../qarc_core/cli.py) · [界面](../qarc_core/index.html) · [浏览器验收](../runs/QARC-NEXT-114/ui_test.log)。
