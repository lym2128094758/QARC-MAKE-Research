from release import *
def make():
    d=tree('HEAD')
    rows=[dict(path=p,bytes=len(x),sha256=sha(x)) for p,x in sorted(d.items()) if not p.startswith(Z)]
    canon={'snapshot':git('rev-parse','HEAD').decode().strip(),'note':'Git blobs excluding delivery copies, not a new preregistration. See per-run receipts for production commits.','official_endpoint':'E01 public aggregate only','record_scope':{'independent_proofs':[3,33,30],'triple_events':17,'distinct_triple_images':15,'A':json.loads(d[L+'A/summary.json']),'B':'cluster-summary.csv and splits.csv','C':'36,000 observations in 1,000 units; 143 events from 86 glosses, shared loss 0','D':'562 score conditions, 70 graph stress conditions, 39,980 pixel forwards, 108 scale trials','F':'6998 images, 10800 permutation-contract traces','replica':'11 identical files'},'files':rows}
    for r in rows:
        assert (R/r['path']).exists()
    out=H/'26_全部实验结果索引.json'
    out.write_bytes((json.dumps(canon,indent=1,ensure_ascii=False)+'\n').encode())
    names=sorted(f.name for f in H.iterdir() if re.match('^[0-9][0-9]_',f.name))
    assert [int(f[:2]) for f in names]==list(range(31))
    s=['# QARC-MAKE　第二轮审查材料','','[总报告](00_最终科研总报告.md)　[PDF](22_中文论文第二版.pdf)　[Word](中文论文第二版.docx)　[转发简报](简报.md)　[投稿判断](28_投稿差距评估.md)','','完整包保留本轮代码、结果、首轮失败、研究报告及可编辑论文。精简包省去部分图形副本和构建归档，保留两套主图约束、真实记录、分片与主要验证脚本。两包均需完整仓库和合法上游缓存才能复跑全部历史结果。','','[完整科研审查包]('+PACK[0]+')　[核心精简审查包]('+PACK[1]+')　[压缩包校验值](release-checksums.txt)','','## 按编号查阅','']
    s+=['- ['+n+']('+n+')' for n in names]
    s+=['','## 核验','', '完整仓库内执行 python -B runs/QARC-NEXT-030/release.py HEAD，对比归档内外字节与保护目录。26 号索引列出原始交付文件的 Git 内容摘要，不含本目录的派生副本和包自身。两份压缩包根目录各含 SHA256SUMS。主要实验执行回执见 [注册表](../QARC-LONG-002/EXPERIMENT_REGISTRY.csv)。']
    (H/'README.md').write_bytes(('\n'.join(s)+'\n').encode())
    print('files',len(rows),'numbered',len(names))
if __name__=='__main__':make()
