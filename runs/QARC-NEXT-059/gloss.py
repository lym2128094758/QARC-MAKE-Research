"""Working distinctions, not a translation of an official category manual."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tasks import *
from recovery import mapped
cases="""盛物的篮或罐/仅桌面|可见球缝和轮廓的比赛用球/仅头盔|有造型的玩偶/真人|体育用球/球形灯|车架踏板与两车轮/健身车|有船体的艇/只见水面|可辨冲浪板体/滑雪板|短裤裤腿/裙摆|汉堡与炸薯条/单独餐具|有乘客车厢的巴士/货车
明显短于膝的裙装/仅见腰带|有钻头或夹头的钻机/螺丝刀|可识别弓身及箭/单一箭头标志|泳衣或泳裤/仅泳帽|可辨罩杯和肩带的胸罩/背心|带链条导板的动力锯/普通手锯|半冠状华丽头饰/普通发箍|有明确礼宾车特征的轿车/普通轿车|猫科或犬科动物/因捕食而入镜的鹰|张贴的宣传画/无内容的墙
衣领下的领带/鞋带|船艇或水上摩托/普通摩托|烘焙杯状麦芬/煎薄饼|独立洁身盆/普通洗手盆|可辨家牛/马|骑乘式水上摩托/普通划艇|有驼峰的骆驼/马|配套西服/普通外套|前翅成鞘的昆虫/蝴蝶|有箱体的盒子/平纸片
有节庆装饰的树/普通松树|两侧卷起的西部宽檐帽/棒球帽|登山杖或徒步背具/普通通勤用品|具酒瓶槽的架子/仅一瓶酒|奶酪或牛奶/空杯|厨房翻铲或刮片/餐叉|有明确帽体的帽饰/仅头发|淋浴喷头与装置/仅浴缸|擦字橡皮/铅笔杆|有凹顶及帽檐的礼帽/针织帽
宽大上翘帽檐的墨西哥帽/普通草帽|可抬送人的医用担架/普通床|包覆眼周的护目镜/普通近视镜|有轮鞋底的轮滑鞋/冰刀鞋|用于切食材的案板/餐盘|有排球拼片纹的球/仅球网|有遮阳帽檐的帽子/遮阳伞|手掷运动圆盘/餐盘|腰部以下的裙装/裤子|餐桌小孔调味瓶/饮料瓶
油炸马铃薯条/薯片|放飞的风筝/鸟|敞口有挞皮的糕点/普通面包|盘绕管体的圆号/动物角|鼻部有角的犀牛/河马|可浸浴的浴盆/洗脸池|山羊的角须或体态/绵羊|有握柄和棒身的球棒/球拍|水母或海星/鱼|可辨马体/骡子
带状粘合材料卷/普通绳圈|开放鞋面带袢的鞋/运动鞋|托茶杯的小碟/单独杯子|有壶嘴的烧水壶/饮水杯|有冷藏室的冰箱/普通柜子|悬挂训练拳靶袋/沙发垫|带盖调鸡尾酒容器/普通水杯|可辨美洲豹玫瑰斑/汽车标志|领带或帽饰/普通长裤|能撬瓶盖的工具/仅瓶盖
沿岸有导航灯的塔/普通高楼|短杆两端配重/长杠铃|凹深盛食物的碗/平盘|可辨小鼠/电脑鼠标|骑乘式机动两轮车/脚踏车|贴头泳帽/仅泳衣|平底有柄煎锅/深汤锅|带推雪铲的机械/只见积雪|有明确制导武器形态的弹体/普通飞机|有活页金属环的夹册/普通书
平浅餐盘/车牌|有口和柄的倒水罐/棒球投手|穿着式救生衣/普通背心|装文具的盒袋/单支笔|有提手的公文箱/登山背包|可辨塑料提袋/织物袋|能辨用途的定型喷雾/无标记喷罐|球拍或运动用球/只见赛场|厨房电动搅拌装置/调音台|以数字显示时间的钟/指针钟
明显抬高鞋跟的鞋/平底鞋|作为食物的鱼虾/仅水中活鱼|长条面包夹馅/空法棍|双脚固定同一雪板/双板滑雪|三条支撑腿的架子/独脚杆|有潜艇艇体和围壳的舰艇/三明治|双螯且尾部有刺的蝎/螃蟹|并排双轮自平衡代步器/滑板|举重训练长凳/公园长椅|折叠玉米或面饼夹馅/普通三明治
轨道列车/公路汽车|野餐用手提篮/普通纸袋|分腿长裤/裙子|带护面格栅的橄榄球盔/自行车盔|有切纸刀和底座的工具/普通剪刀|可辨枪械或弓箭/锤子|圆底深炒锅/平底煎锅|有把手可倒液体的壶罐/无柄碗|体大宽嘴的河马/犀牛|卷筒卫生纸/普通打印纸
有杯肚的葡萄酒杯/啤酒罐|能辨种类的金丝雀/仅见黄色小鸟|房屋或商店建筑/仅见路面|可确认雄性的牛/仅见牛群|牡蛎不规则贝壳与肉/扇贝|可辨便利商店门面/普通民宅|有伞衣和悬挂带的降落伞/雨伞|橙子果实/橙色衣服|能辨马驴杂交的骡/仅靠长耳|可辨食用南瓜或西葫芦/壁球用具
仅一轮的骑行器/普通自行车|虾蟹或牡蛎/有鳍鱼类|可辨胡萝卜根或切块/单凭橙色|可辨牛仔布长裤/牛仔外套|有盆体的栽植容器/仅花朵|有封口的信封/信纸|糖果块或包裹糖/一般糕点|竞赛队服/普通休闲衣|装运餐具的托盘/固定桌面|旅行箱或背包/只有衣物
有伞骨和伞面的手持伞/降落伞|体操窄长横木/普通座椅|双筒望远装置/单筒镜头|扁平鳐鱼和翼状胸鳍/轮滑鞋|有风箱的手风琴/钢琴|可辨柳叶和枝条的柳树/仅一棵树|环形冠冕头饰/牙冠|防护头盔/一般布帽"""
pairs=cases.replace('\n','|').split('|')
raw=list(rows(R/'QARC-NEXT-049/glossary.csv'));assert len(pairs)==len(raw)==138
names=[mapped(p) for p in [O/'class-descriptions-boxable.csv',P/'oi5names.csv',D/'oi6.csv',P/'oi7names.csv']]
par=collections.defaultdict(set);children=collections.defaultdict(set)
def walk(z):
 for c in z.get('Subcategory',[]):par[c['LabelName']].add(z['LabelName']);children[z['LabelName']].add(c['LabelName']);walk(c)
walk(load(O/'bbox_labels_600_hierarchy.json'))
changes={'Football':'Football 类运动用球（具体球种须复核）','Horn':'圆号候选（旧版 Horn 范围待核）','Ball':'球类实物（体育器材）','Boat':'船或艇','Muffin':'麦芬蛋糕','Lifejacket':'救生衣（旧版，勿直接扩为所有个人浮具）','Squash':'食用瓜类（含南瓜及西葫芦，具体种类待核）','Carnivore':'食肉目哺乳动物','Pitcher':'有柄倒水罐','Mouse':'鼠（哺乳动物）','Orange':'橙子果实','Jaguar':'美洲豹（动物）','Dairy':'乳制品','Volleyball':'排球实物','Ball':'体育用球状物','Skirt':'半身裙','Stretcher':'医用担架','Drill':'钻孔工具','Luggage and bags':'行李和箱包'}
review=set('Container|Football|Fast food|Miniskirt|Bow and arrow|Swimwear|Tiara|Limousine|Carnivore|Poster|Cattle|Suit|Box|Hiking equipment|Hat|Goggles|Salt and pepper shakers|Marine invertebrates|Saucer|Fashion accessory|Hair spray|Sports equipment|Seafood|Weapon|Jug|Canary|Building|Bull|Oyster|Convenience store|Mule|Shellfish|Sports uniform|Luggage and bags|Willow|Crown|Helmet|Mouse|Mixer|Segway|Lifejacket|Horn'.split('|'))
out=[]
for z,p in zip(raw,pairs):
 m=z['mid'];e=z['english'];assert names[0][m]==e
 a,b=p.split('/');alt=[x.get(m,'') for x in names[1:]];diff=any(v!=e for v in alt)
 fmt=lambda vals:' | '.join(sorted(names[0].get(v,'Entity') for v in vals if v!='/m/0bl9f'))
 stage='核对版本边界' if diff else '核对范围或可辨性' if e in review else '常规复核'
 out.append(dict(**z,suggested=changes.get(e,z['chinese']),v5=alt[0],v6=alt[1],v7=alt[2],parents=fmt(par[m]),children=fmt(children[m]),example=a,nonexample=b,review=stage,meaning='只有上位特征不足以确认本类。下位例须自身可见。定义有歧义时保留未决。'))
write(H/'glossary.csv',out);write(H/'priority-glossary.csv',[r for r in out if r['review']!='常规复核'])
print(len(out),collections.Counter(r['review'] for r in out))