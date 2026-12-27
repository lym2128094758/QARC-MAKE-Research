"""Local double-blind review store. Readers never receive their partner's answers."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, os, re, secrets, sqlite3
ROOT=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))/'QARC-032-042'
P=ROOT/'private'
REPO=Path(os.environ.get('QARC_REPO','E:/QARC-MAKE-Research'))
CHOICES={'1':'存在','0':'不存在','?':'无法判断','X':'图片质量不足','D':'类别定义不明确'}
GUIDE={
'animal':'动物。按当前类别体系识别非人动物，如鸟、猫、狗、马、羊、牛、象、熊、斑马和长颈鹿。人不计。其他动物若范围存疑选不确定。',
'food':'食物。可供食用的食品，包括水果、蔬菜、三明治和菜肴。仅有餐具不计。',
'accessory':'个人配饰。包括背包、伞、手提包、领带、行李箱等。仅有一般衣物不计。',
'sports':'运动器材。包括飞盘、滑雪板、运动球、球棒与手套、滑板、冲浪板及球拍。只有运动场景不计。',
'sports ball':'运动用球。包括足球、网球等运动器材。圆形物体本身不足以认定为球。',
'dining table':'餐桌。供进餐使用的桌子。难以区分办公桌时选不确定。',
'carrot':'胡萝卜。整根或可辨认的切块均可。不能仅凭橙色判断。',
'frisbee':'飞盘。可投掷的休闲或运动用圆盘，不含普通餐盘。',
'wall-panel':'墙面板。附着在墙面上的板件。普通墙面、砖缝和画框不自动计入。',
'oven':'烤箱。用于烘焙或烤制食物的厨房设备，单独的微波炉不计。',
'tie':'领带。系在衣领下的带状配饰。',
'sandwich':'三明治。面包夹馅制成的食物。',
'Stationary bicycle':'固定式健身车。供原地骑行训练的器材，不是临时停放的普通自行车。',
'Sports equipment':'运动器材。用于体育锻炼或竞赛的物件。只有运动场景不计。',
'Digital clock':'数字时钟。以数字显示时间的钟，单独的指针式时钟不计。',
'Organ':'管风琴或风琴类键盘乐器。此处指乐器，不指人体器官。无法判断乐器类型时选不确定。',
'Musical instrument':'乐器。用于演奏音乐的器具，如吉他、钢琴、风琴或鼓。一般音响设备不计。',
'Limousine':'豪华礼宾轿车。仅有普通轿车外观不足以判断，无法确认时选不确定。',
'Lynx':'猞猁。具有短尾、耳尖长簇毛等特征的猫科动物。其他猫科动物不计。',
'Stretcher':'医用担架。用于抬送或转运病人的装置，含担架床。',
'Roller skates':'轮滑鞋。鞋底有供滑行的滚轮，包括直排与双排轮。冰刀鞋不计。',
'Snowmobile':'雪地摩托。借助履带与滑橇在雪地行驶的机动载具，普通雪橇不计。',
'Marine mammal':'海洋哺乳动物。包括鲸、海豚、海豹等。鱼类不计。'}
def load():
    data=json.loads((P/'crosswalk.json').read_bytes())
    if len(data)!=38 or len(set((r['dataset'],r['u'],r['q']) for r in data))!=38:raise ValueError('待核对表行数或主键有误')
    for r in data:
        if r['name'] not in GUIDE:raise ValueError('类别说明缺失')
    return data
def subset(data):
    tasks={}
    for r in data:
        if r['direct_label']=='':tasks[r['token']]=r
    return tasks
class Store:
    def __init__(self,path,data):
        self.data=data;self.tasks=subset(data)
        self.db=sqlite3.connect(path,timeout=10)
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS manifest(h TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS users(role TEXT PRIMARY KEY, alias TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, digest BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS votes(role TEXT, task TEXT, choice TEXT, reason TEXT, utc TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(role,task));''')
        fingerprint=hashlib.sha256(json.dumps([data,GUIDE],sort_keys=True).encode()).hexdigest()
        with self.db:
            if not self.db.execute('SELECT 1 FROM manifest').fetchone():self.db.execute('INSERT INTO manifest VALUES (?)',(fingerprint,))
            if self.db.execute('SELECT h FROM manifest').fetchall()!=[(fingerprint,)]:raise ValueError('待核对表或指导语已改变。请先核查版本。')
        self.role=None
    def login(self,role,alias,pin):
        alias=alias.strip().upper()
        if role not in ('A','B','C') or not re.fullmatch('[A-Z0-9_-]{3,24}',alias) or len(pin)<6:raise ValueError('编号请用 3 至 24 位英文字母、数字、横线或下划线，口令至少 6 位。')
        if role=='C' and not self.ready():raise ValueError('需待两名独立标注员均完成全部任务。')
        old=self.db.execute('SELECT alias,salt,digest FROM users WHERE role=?',(role,)).fetchone()
        salt=old[1] if old else secrets.token_bytes(16)
        h=hashlib.pbkdf2_hmac('sha256',pin.encode(),salt,250000)
        if old:
            if old[0]!=alias or not secrets.compare_digest(old[2],h):raise ValueError('本席位已有登记，请检查编号与口令。')
        else:
            try:
                with self.db:self.db.execute('INSERT INTO users VALUES (?,?,?,?)',(role,alias,salt,h))
            except sqlite3.IntegrityError:raise ValueError('不同席位须使用不同的匿名编号。')
        self.role=role
    def ready(self):
        return self.db.execute("SELECT COUNT(*) FROM votes WHERE role IN ('A','B')").fetchone()[0]==2*len(self.tasks)
    def pending(self):
        if not self.role:raise ValueError('请先登记')
        done={t for t, in self.db.execute('SELECT task FROM votes WHERE role=?',(self.role,))}
        want=set(self.tasks)
        if self.role=='C':
            if not self.ready():raise ValueError('独立标注尚未完成')
            want={k for k,v in self.pairs().items() if not consensus(v)}
        return sorted(want-done,key=lambda k:hashlib.sha256((self.role+k).encode()).digest()),len(want)
    def save(self,k,value,reason):
        if value not in CHOICES or not reason.strip() or len(reason)>1000:raise ValueError('请选择判断并填写 1 至 1000 字理由。')
        if k not in self.pending()[0]:raise ValueError('任务已提交或当前席位不可见。')
        with self.db:self.db.execute('INSERT INTO votes(role,task,choice,reason) VALUES(?,?,?,?)',(self.role,k,value,reason.strip()))
    def pairs(self):
        result={k:{} for k in self.tasks}
        for role,k,c in self.db.execute('SELECT role,task,choice FROM votes'):result[k][role]=c
        return result
    def export(self,folder):
        paired=self.pairs();stats=agreement(paired)
        rows=[];diff=[]
        for r in self.data:
            k=r['token'];v=paired.get(k,{})
            x=r['direct_label']
            if x=='' and self.ready():x=consensus(v) or v.get('C','')
            x=str(x) if str(x) in ('0','1') else ''
            rows.append(dict(dataset=r['dataset'],u=r['u'],q=r['q'],label=x))
        if self.ready():
            for k,v in paired.items():
                if not consensus(v):diff.append([k,v['A'],v['B'],v.get('C','')])
            writecsv(folder/'disputes.csv',['token','A','B','C'],diff)
            audit=[]
            for role,alias,task,c,why,when in self.db.execute('SELECT v.role,u.alias,v.task,v.choice,v.reason,v.utc FROM votes v JOIN users u ON u.role=v.role ORDER BY v.task,v.role'):
                audit.append([role,alias,task,c,"'"+why,when])
            writecsv(folder/'votes-private.csv',['role','alias','token','choice','why','utc'],audit)
        writecsv(folder/'reviewed.csv',['dataset','u','q','label'],[list(r.values()) for r in rows])
        stats['slots_filled']=sum(r['label']!='' for r in rows)
        stats['remaining']=len(rows)-stats['slots_filled']
        return stats
def writecsv(path,h,rows):
    tmp=path.with_suffix('.csv.part')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(rows)
    tmp.replace(path)
def consensus(v):
    return v.get('A') if v.get('A') in ('0','1') and v.get('B')==v.get('A') else ''
def agreement(pairs):
    paired=[(v['A'],v['B']) for v in pairs.values() if 'A' in v and 'B' in v]
    n=len(paired)
    result={'unique_tasks':len(pairs),'paired':n,'submitted':{role:sum(role in v for v in pairs.values()) for role in 'ABC'},'agreement_5':None,'kappa_5':None,'disagreements':None,'uncertain_or_unreadable':None}
    if n==len(pairs) and n:
        a,b=map(Counter,zip(*paired));chance=sum(a[x]*b[x] for x in CHOICES)/n**2
        same=sum(x==y for x,y in paired);observed=same/n
        result.update(agreement_5=observed,kappa_5=(observed-chance)/(1-chance) if chance<1 else None,disagreements=n-same,uncertain_or_unreadable=sum(x in '?XD' or y in '?XD' for x,y in paired))
    return result
