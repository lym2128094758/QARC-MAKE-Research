# 复现与完整结果读取

从 `paper-MAKE-E-L0/research-validation-20261225` 运行。Windows 原批次使用 Python 3.14.5、NumPy 2.4.6、SciPy 1.17.1。依赖见[锁定版本](../../requirements.txt)，参数见[实验配置](../../experiment_config.json)。所有命令只用 CPU，每次输出应指定新的路径。

```powershell
python -m pip install -r requirements.txt
python -B -m tests.validate --out replay-validation
python -B audit.py
python -B initial_check.py
python -B -m tests.benchmark --repo ../.. --out replay-timings
python -B tests/legacy_audit.py --repo ../.. --out replay-legacy
python -B -m qarc_v2 examples/four_node_star.json --method withdraw-matching --delta 1 --verify
python -B codex-audit/reproducibility/results.py --out complete-results.json
```

`results.py` 解压现有逐例数据，按编号 08 的分片索引把原始 JSON 重建为相同字节，并校验原 SHA-256。省去 `--out` 可只输出从案例和汇总验证的关键计数。

用 Python 读取 gzip JSONL。

```python
import gzip
import json

with gzip.open("evidence/windows-cases.jsonl.gz", "rt", encoding="utf-8") as rows:
    for line in rows:
        record = json.loads(line)
        # record["input"] and record["result"] describe one synthetic instance.
```

[原离线打包工具](local_package_review.py) 保存最初交付的归档流程。用它在一份本地原交付目录副本中重建该布局。当前 GitHub 布局的完整 JSON 使用 [results.py](results.py)。[证据索引](../EXPERIMENT_EVIDENCE_INDEX.md)
