from pathlib import Path
import csv,numpy as np
H=Path(__file__).resolve().parent
words="""容器|足球类用球（球种不明时不确定）|玩偶|球类物体|自行车|小船或艇|冲浪板|短裤|快餐|公共汽车|迷你裙|钻孔工具|弓和箭|泳装|胸罩|链锯|宝冠式头饰|礼宾豪华轿车|食肉目动物|海报|领带|水上载具|松饼蛋糕|坐浴盆|牛类|喷射式水上摩托|骆驼|西装套装|甲虫|箱盒|圣诞树|牛仔帽|徒步装备|酒瓶架|乳制品|锅铲或刮刀|帽子|淋浴装置|橡皮擦|软呢礼帽|墨西哥宽边帽|担架|护目镜|轮滑鞋|砧板|排球|遮阳帽|飞盘|裙子|盐和胡椒调味瓶|炸薯条|风筝|馅饼挞|号角类乐器，不包括动物的角|犀牛|浴缸|山羊|棒球棒|海洋无脊椎动物|马|胶带|凉鞋|茶碟|水壶|冰箱|拳击沙袋|调酒摇壶|美洲豹|时尚配饰|开瓶器|灯塔|哑铃|碗|鼠类动物，不包括电脑鼠标|摩托车|泳帽|平底煎锅|除雪车|导弹|活页夹|盘子|带把水罐|救生衣|铅笔盒|公文包|塑料袋|发胶喷雾|体育器材|厨房搅拌器|数字时钟|高跟鞋|海鲜|长棍三明治|单板滑雪板|三脚架|潜水艇|蝎子|双轮平衡车|健身训练凳|墨西哥夹饼|火车|野餐篮|长裤|美式橄榄球头盔|裁纸器|武器|炒锅|带柄壶罐|河马|卫生纸|葡萄酒杯|金丝雀|建筑物|公牛|牡蛎|便利店|降落伞|橙子|骡子|南瓜或西葫芦类|独轮车|贝类或甲壳类水产|胡萝卜|牛仔裤|花盆|信封|糖果|运动队服|上菜托盘|箱包|雨伞|平衡木|双筒望远镜|鳐类|手风琴|柳树|王冠|头盔""".split('|')
z=np.load('E:/QARC-Research-Assets/public-rebuild-v1/predictions/vit-full/scores.npz')
ix=sorted(set(int(r['node']) for r in csv.DictReader((H.parent/'QARC-NEXT-052/new-labels.csv').open()) if r['axis']=='old601'))
assert len(ix)==len(words)
with (H/'glossary.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.writer(f);w.writerow(['mid','english','chinese']);w.writerows(zip(z['mids'][ix],z['names'][ix],words))
