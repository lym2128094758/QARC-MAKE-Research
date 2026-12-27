"""Rebuild numbered review materials from canonical files; no score inputs."""
from pathlib import Path
import csv,json,re,shutil,os,hashlib,zipfile,subprocess as sp
Z=Path(__file__).resolve().parent
R=Z.parents[1];P=R/'paper/internal-v2';M=Z.parent/'QARC-NEXT-018';L=Z.parent/'QARC-LONG-002'
def put(p,s):p.write_bytes((s.strip()+'\n').encode('utf8'))
def indexed(files):
    return {str(p.relative_to(R)).replace('\\','/'):p for p in files if p.is_file()}
def compress(p,files):
    with zipfile.ZipFile(p,'w') as z:
        entries=[]
        for name,x in sorted(files.items()):
            raw=x.read_bytes()
            zi=zipfile.ZipInfo(name);zi.compress_type=zipfile.ZIP_DEFLATED;z.writestr(zi,raw)
            entries.append(hashlib.sha256(raw).hexdigest()+'  '+name)
        z.writestr(zipfile.ZipInfo('CHECKSUMS.txt'),'\n'.join(entries)+'\n')
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
def remap(text,p):
    def edit(m):
        name=m[1]
        if re.match(r'(?:https?:|#)',name):return m[0]
        target=(p.parent/name.split('#')[0]).resolve()
        assert target.exists(),(p,name)
        return ']('+os.path.relpath(target,Z).replace('\\','/')+('#'+name.split('#')[1] if '#' in name else '')+')'
    return re.sub(r'\]\(([^)]+)\)',edit,text)
def organize():
    for module,num in [('A','05'),('A','06'),('C','07'),('C','08'),('B','10'),('F','11'),('A','16'),('replica','19')]:
        f=next((L/module).glob(num+'_*'))
        if f.suffix=='.md':put(Z/f.name,remap(f.read_text('utf8'),f))
        else:shutil.copyfile(f,Z/f.name)
    put(Z/'21_中文论文第二版.md',remap((P/'README.md').read_text('utf8').split('[数学证明附录]')[0],P/'README.md')+'\n\n'+(P/'appendix.md').read_text('utf8'))
    for a,b in [('QARC-018-zh.pdf','22_中文论文第二版.pdf'),('references.bib','27_参考文献与依据.bib'),('QARC-018-zh.docx','中文论文第二版.docx')]:shutil.copyfile(P/a,Z/b)
    tex={x.relative_to(P).as_posix():x for x in [P/'main.tex',P/'references.bib',*(P/'figures').glob('*.pdf')]}
    tex['WORDNET-LICENSE.txt']=L/'C/WORDNET-LICENSE.txt';compress(Z/'23_论文完整LaTeX源码.zip',tex)
    figs=indexed([*(P/'figures').glob('*'),M/'figures.py',L/'A/plots.py',L/'B/report.py',L/'C/figures.py',L/'D/analyze.py',L/'C/WORDNET-LICENSE.txt',L/'A/seed-prefix.svg',L/'A/paired-cluster.svg'])
    compress(Z/'24_论文全部图表.zip',figs)
    src=indexed([p for root in (M,L) for p in root.rglob('*') if p.suffix in ('.py','.ps1','.lock') and p.name!='worker.lock' and '_build' not in p.parts]+[M/'scope.md',*L.glob('*/PLAN.json'),L/'D/grid-plan.json',L/'EXPERIMENT_QUEUE.json',L/'NEXT_RESUME.md',L/'C/WORDNET-LICENSE.txt',L/'replica/sparse.txt',L/'B/stats-plan.json',L/'C/sources.json',M/'source-blobs.csv',L/'C/README.md',L/'PLAN.json'])
    compress(Z/'25_实验配置与复现脚本.zip',src)
    desc=[
    ('D,K', 'Open Images test','3000，D=2751','冻结单终点，无新随机流','强，条件确认','可访问性筛选','新队列确认'),
    ('定理1','OI、COCO、FSD','1278655 次','历史多条件','数学与实测吻合','重复单位','不同权限'),
    ('展示点释放','OI、COCO','445876 次','确定性','实现反例','旧代码不合合同','回归测试'),
    ('K/D 与交集','OI旧验证','3000','历史分折2027','条件描述','尺度更替','独立映射'),
    ('D_r','OI等旧缓存','163278 次','确定性','逻辑验证','非总位移','单独总额模型'),
    ('定理2','OI、COCO','10421阳性','确定性','重建全部阳性','有重复','新查询'),
    ('L1 盒与对偶','旧视觉','8700反链；63639状态','确定性','解析交叉验证','网格精度','外部复算'),
    ('命题5','OI共同图','6记录','确定性','实例存在','单条件','独立结构'),
    ('删边单调性','OI、COCO','17487000次对比','边标识哈希','同图干预','非删除概率估计','跨图回放'),
    ('式7','OI两图','2501及1200条','确定性','历史路径求解','逐格与去重依赖路径','独立重解更多变体'),
    ('e_Q','OI、COCO','3000及3998','确定性','同权限','前四打平','长束前瞻'),
    ('W_b','OI、COCO','134及91；另378对','20261226/27','配对探索','共同支持不足','补真实标签'),
    ('留存掩码交集','COCO','3907','50次历史排列','不可估证明','交集为空','重新设计覆盖人群'),
    ('共同D配对','COCO','3998','20261227','配对探索','扰动异向','独立退化'),
    ('音频分支','FSD50K','219组','20261228','存在性','一条分支','新录音'),
    ('标签顺序','历史多轨','见位序回执','确定性','位图逐键','共享索引','新实现'),
    ('式8','OI','121子集及1200、2501','整数穷举','闭合双界','事后目标','外部核查'),
    ('最短证书','OI、COCO','17条15图','确定性','全部端点','同一分数','独立媒体'),
    ('分折与删除','OI、COCO、FSD','3000/3998/219','10或30，见A/PLAN','配对探索','跨种子变号','新预注册'),
    ('共享与逐格','OI','3000图像','831001和前五种子','聚类探索','旧表和重叠留出','新留出'),
    ('结构相容性','PWN3.0','40000训练/250拟合/1000分析','42,123,3407,2024,2025','零损失构造','训练端富集','独立业务本体'),
    ('共同D','COCO','3998图像','D/PLAN十种子','重新推理','共同分母选择','新噪声分布'),
    ('消融与扰动','OI、COCO','562格','D/PLAN十种子及确定组','受控回放','人为扰动','自然分布'),
    ('两端筛查','旧两图及生成图','6998及108项','42,123,3407','逐条一致','机器特定','跨设备'),
    ('一次可行性','OI、COCO','3000/3998','全24序','公平动作空间','缺失真值','前瞻标注')]
    with (M/'claim-evidence.csv').open(encoding='utf8') as f:rows=list(csv.reader(f))
    add=['数学定义','数据集','样本量与分母','随机种子或随机性','证据强度','问题','补强','独立单位','复核命令']
    with (Z/'02_论文主张与证据矩阵.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(rows[0]+add)
        for i,(r,d) in enumerate(zip(rows[1:],desc,strict=True),1):
            cmd={17:'NEXT-018/verify.py --local',18:'NEXT-018/verify.py --local',19:'LONG-002/A/statistics_a.py',20:'LONG-002/B/independent.py',21:'LONG-002/C/verify.py --local',22:'LONG-002/D/analyze.py',23:'LONG-002/queue_long.py grid',24:'LONG-002/D/real.py',25:'LONG-002/F/verify.py'}.get(i,'NEXT-018/check.py')
            w.writerow(r+list(d)+['按图像、音频按录音组' if i in [2,16,19] else '录音组' if i==15 else '释义组' if i==21 else '图像与工程输入分列' if i==24 else '图像（确定性优化按记录）','python -B runs/QARC-'+cmd])
    print('review documents and 25 evidence chains rebuilt')
if __name__=='__main__':organize()
