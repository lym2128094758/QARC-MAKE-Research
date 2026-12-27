# NEXT-017　中文内部初稿与核验记录

[阅读论文 PDF，含证明附录](../../paper/internal-v1/QARC-017-zh.pdf) · [连续正文与参考文献](../../paper/internal-v1/README.md) · [证明与真实案例附录](../../paper/internal-v1/appendix.md) · [全部科研图源](../../paper/internal-v1/figures)

[主张证据矩阵](claim-evidence.csv) · [逐文件版本](source-blobs.csv) · [数字与公式差异](数字与公式差异.csv) · [文献核对与缺口](文献核对与缺口.md) · [内部模拟审稿](内部模拟审稿.md) · [合作者简报](简报.md)

## 交付边界

工作稿来自独立仓库 001f612，实验快照为 aab5252，原作者维护稿及计划来自只读 dfa52ae。[来源清单](sources.json)记录逐份提交、字节摘要和行数。论文沿用原作者的两层审计设定、权限定义和研究定位，保留必要的理论条件。新增推导及对照属于本团队内部整合，不推断个人贡献比例。正文未署名，不代签，不用于外部投稿。

第 6.1 节只引用已发布正式汇总。没有读取正式测试图像、测试索引、打分文件或逐图结果。核验时只读取已发布主表和另轮静态汇总。矩阵列出求解器和配置的路径及 Git 对象号，版本追踪不执行正式求解器。其余数据均归入探索性分析。未重新拟合、推理或补标。没有把原作者 v1 历史数字填入本稿。

## 既有研究的取舍

|阶段|在稿件及证据中的用途|
|---|---|
|001–002|确认历史输入缺口和公开视觉数据重建来源。历史冻结包不全，保留问题记录，使用可核验的新队列。见 [001](../QARC-NEXT-001/README.md) 和 [002](../QARC-NEXT-002/README.md)。|
|003–005|匹配、投影、基线和分数尺度敏感性。采用 [004 活动预算对照](../QARC-NEXT-004/README.md) 的问题边界和 005 前八贪心反例。|
|006–007B|独立拟合和已签核冻结报告仅支持单一主终点。COCO-Stuff 为独立视觉分析队列，未并入主分母。|
|008–009|撤回、JPEG 和 [原计划覆盖核对](../QARC-NEXT-009/缺口清单.md)。不将预检与后续扩展重复累计。|
|010–011|共同图、监督模型、反链、校准、位移证书及唯一束。按历史实际运行的求解器归属。|
|012 与 LONG-001、013|校准映射、录音组分支、掩码顺序恢复。复核旧位图时必须使用 [顺序侧车](../QARC-NEXT-013/evidence/query-order.json)。|
|014–015|全策略共同留存覆盖与停止补标。留存质量不可估计。|
|016 与补充核验|资格及权限、小证书、正文修订、原边删边与共享森林。新稿不把共享路径优化描述为独立数据复现。|

## 可复核的命令

在完整 Git 克隆根目录运行，使用 Python 3.12，保持断言开启。Windows 使用 PowerShell。前三项仅用标准库。最后一项需要 Poppler 的 pdftotext。已提交的 PDF 和 HTTP 回执可离线复核。

~~~powershell
$env:PYTHONUTF8='1'
$r='runs/QARC-NEXT-017'
python -B runs/QARC-NEXT-016/verify16.py --hash
python -B runs/QARC-NEXT-016/proof_checks.py
python -B runs/QARC-NEXT-016/followup/public.py --hash
python -B "$r/trace.py"
python -B "$r/check.py"
python -B "$r/verify_package.py" HEAD
~~~

[原始公开核验日志](public.log) · [版本核验](trace-01.log) · [六条原键验证](cases-01.log) · [脱敏案例及可行编辑](cases.json) · [链接状态](links.csv) · [最终编译](build-06.log)。矩阵的快照列固定所有历史数据、代码与配置，最后修改提交只指每行首个证据文件。新增程序和文字以包含本目录的提交为准。

完整回接旧验证缓存、重画图、联网重验文献入口和重新排版为可选步骤，建议在独立副本运行。使用 [011 锁定依赖](../QARC-NEXT-011/requirements.txt)、[016 输入](../QARC-NEXT-016/inputs.json)和公开标签文件。图形需 Microsoft YaHei，排版用 Windows SimSun、KaiTi、Microsoft YaHei、Pandoc 3.10.2 与 TeX Live 2026 XeLaTeX。图形 SVG 保留可编辑文字，PDF 内嵌字体，PNG 为预览。字体和 PDF 时间戳会影响跨环境字节摘要。

~~~powershell
$env:QARC_ASSETS='E:\QARC-Research-Assets'
$py=Join-Path $env:QARC_ASSETS 'QARC-NEXT-011\venv\Scripts\python.exe'
foreach ($name in 'cases','figures','links','build','check') {
    & $py -B "$r/$name.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed $name" }
}
~~~

[最终数字与渲染检查](check-03.log) · [文件摘要](SHA256SUMS) · [版本化文件验证器](verify_package.py)

公开核对能验证已列的路径、原阳性键、组合最优值及表中统计。六例来源重建还需要旧验证实际分数与标签轴，无法用公开证据代替完整原始分数。此次未重跑全部历史推理，也没有第三方清洁环境签核。
