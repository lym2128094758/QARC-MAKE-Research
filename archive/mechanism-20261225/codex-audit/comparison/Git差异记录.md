# Git 差异记录

- 最初本地审计基线为 `488ab1fe0ce36d8c166e9cfcaa0a7dde0e21459e`，当时 `START_HERE.md` 未跟踪。原算法树 `paper-MAKE-E-L0/repro` 在远端交接版本上使用同一树对象。见[本地审计来源](../../source_provenance.json)。
- 同步增量以研究分支提交 `2f86098919dd17048efc067ba4f0ba43006c6e04` 为父基线。核心算法、研究人员已有的原始证据与正式论文均沿用其基线文件。改动明细见 [PR #1](https://github.com/Deep-FlowQuiet/CASM/pull/1/files)。
- [原始交付 SHA-256 清单](local-delivery-SHA256SUMS.txt) 以初次本地交付为根，路径随 GitHub 归档迁移。远端验签使用[本次归档 SHA-256](../SHA256SUMS.txt)，对应这次提交目录。

在研究分支上从仓库根目录查看增量。

```powershell
git diff --stat 2f86098919dd17048efc067ba4f0ba43006c6e04..HEAD
git diff --check 2f86098919dd17048efc067ba4f0ba43006c6e04..HEAD
```
