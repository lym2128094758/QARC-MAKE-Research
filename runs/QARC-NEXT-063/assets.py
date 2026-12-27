"""Derive minimum requests from actual unmatched digests, never from a manually transcribed list."""
from pathlib import Path
import csv,json
H=Path(__file__).resolve().parent;R=H.parent
rows=list(csv.DictReader((R/'QARC-NEXT-057/inventory.csv').open(encoding='utf-8-sig')))
out=[]
for r in rows:
 if r['prior']=='EXACT_BYTES':continue
 n=r['key'];k=3;purpose='归档一致性';need='原件';role='B01';dep='SHA 对照';reb='不能由现有文件保证原字节'
 if r['scope']=='image':
  purpose='原始图像和推理版本';role='B01、P01、P02';dep='图像 → JIT 推理 → 五折 → 逐束和退化'
  need='若只复核分数后计算，无需图像；全字节复现需原件'
 elif n=='validation-images-with-rotation.csv':
  k=4;purpose='截断元数据';need='无';reb='full 前缀已命中';dep='历史版本 → 元数据体检'
 elif n.endswith('.npz'):
  k=1 if n.startswith('scores601_crossfit') else 2;purpose='监督外的视觉分数及校准前相似度';role='B01、P02'
  if k==1:role+='、P01、P03、P04'
  dep='IDs、MIDs、scores → 反链与事件 → L0/L1/M5 → 图3/4' if k==1 else '顺序分数 → 骨干诊断或退化逐图比对 → 图3/5'
  need='同序列完整分数及轴、查询规则、折与校准证据；不要求外传媒体'
  reb='可重算同ID替代；原图、原模型、依赖与数值路径齐备才可能同字节'
 elif n in ['download_manifest.csv','selected_3000.csv']:
  purpose='下载和回填轨迹' if n.startswith('download') else '实际成功样本状态'
  dep='候选 → 逐次下载状态 → 成功去重和排序 → 冻结集合'
  if n.startswith('selected'):k=4;reb='可从完整下载清单按原脚本导出';need='有原下载清单即可'
  else:need='仅追溯下载顺序、失败和旧图复用时需原清单；最终ID不能确定状态'
 elif 'calibration' in n:
  k=4;dep='cos → 2027五折 → 参数表及误差';purpose='校准审计';need='含cos的原矩阵及适配数值环境';reb='可重算字段，序列化字节未保证'
 else:
  k=4;purpose='逐例结果或聚合缓存';reb='有相应原分数后可重跑逻辑，LP数值与文件字节另核'
  role+=('、P02' if n.startswith(('m6','rn50')) else '、P01、P02、P03、P04')
  dep='ViT分数 → step0/L0事件 → M4证书或M5质量'
  if n.startswith('m6'):dep='ViT与两套退化分数 → 双轨聚合'
  if n.startswith('rn50'):dep='RN50分数 → 三预算事件'
  need='上述输入及冻结脚本；仅原输出核对或全字节归档才需对应原文件'
 if r['status']=='EXACT_BYTES':need='无，已精确恢复'
 out.append(dict(优先级=k,文件=n,历史路径=r['path'],字节=r['expected_bytes'],SHA256=r['target'],状态=r['status'],用途=purpose,依赖=dep,影响=role,可重建性=reb,尝试='同ID复核、原链接、项目树、归档、Git、精确摘要' if r['scope']=='image' else '项目树、归档、Git、生成或依赖检验',最小条件=need))
assert len(out)==192
with (H/'dependencies.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(sorted(out,key=lambda r:r['优先级']))
print(len(out),sum(r['状态']=='EXACT_BYTES' for r in out))
