"""Independent structural and count checks of aggregate evidence. No original test records."""
from pathlib import Path
import csv,collections,json,hashlib,sys,math
R=Path(__file__).resolve().parent.parent
def path(n,s):return R/('QARC-NEXT-%03d'%n)/s
def rows(n,s):return list(csv.DictReader(path(n,s).open(encoding='utf-8-sig')))
def load(n,s):return json.loads(path(n,s).read_bytes())
def result():
 assert __debug__
 base=rows(56,'acceptance-baseline.csv')
 assert len({r['ID'] for r in base})==41
 v=rows(10,'evidence/visual-cells.csv');l=rows(10,'evidence/l1-cells.csv')
 assert len(v)==128 and sum(r['lane']=='candidate113' for r in v)==113
 for r in v+l:
  n,d,k=map(int,[r['N'],r['D'],r['K']]);assert 0<=k<=d<=n
  for u,num,den in [('K_D',k,d),('K_N',k,n),('D_N',d,n)]:
   if den:
    a=num/den;assert abs(a-float(r[u]))<1e-10
    assert float(r[u+'_lo'])-1e-12<=a<=float(r[u+'_hi'])+1e-12
 assert sum(int(r['N']) for r in v)==445876
 assert len(l)==36 and all(int(r['reference_count'])==16 and float(r['max_full_graph_residual'])<1e-8 and float(r['max_certified_gap'])<=1e-8 for r in l)
 anti=load(10,'evidence/anti4-summary.json')
 assert anti['joint_feasible']-anti['joint_feasible_singleton_infeasible']==anti['structure_eligible']==7292 and not anti['mismatches']
 s=rows(39,'summary.csv');assert len(s)==23 and any((r['model'],r['method'],r['K'],r['D'])==('oidv2','z','3','2431') for r in s)
 a=rows(34,'actions.csv');assert len({r['group'] for r in a})==10
 nxt=rows(53,'sequential.csv')
 for r in nxt:
  assert int(r['top'])==int(r['both'])+int(r['only_top']) and int(r['sequential'])==int(r['both'])+int(r['only_seq'])
 assert any(r['ds']=='oi' and r['model']=='vit' and r['k']=='4' and r['b']=='1' and (int(r['top']),int(r['sequential']))==(343,462) for r in nxt)
 vv=rows(8,'evidence/m6-table.csv');assert len(set(r['quality'] for r in vv))>=3
 for r in vv:assert int(r['common_D'])+int(r['new_D_enter'])==int(r['D'])
 m=rows(60,'masks.csv');assert len(m)==3127 and not any(int(r['common53']) or int(r['enum24']) for r in m)
 y=rows(59,'evidence.csv');assert len(y)==373 and len(set((r['group'],r['key'],r['concept']) for r in y))==373
 assert len(rows(30,'02_论文主张与证据矩阵.csv'))==25
 old=load(58,'historical.json')
 for i,j in enumerate([94,105,41]):
  assert int(old['L0'][i][2].split('/')[0])==j==sum(map(int,old['L0'][i][-1].split('/')))
  assert int(old['L0'][i][4].split('/')[0])==[68,68,26][i]
 assert sum([1780,2770,2997,3000])==10547
 assert round(126/188*100,1)==67.0
 stats=load(58,'step0_confirm_results.json');assert stats['eq']['tested']==sum(z['finite'] for z in stats['stats']['anti4'].values())==10543
 assert stats['eq']['mis_b']==stats['eq']['mis_s']==0
 assert stats['eq']['tp']==3 and stats['eq']['tn']==10540
 assert load(61,'avian-summary.json')['summary']['K']==0 and load(61,'avian-summary.json')['summary']['N']==21150
 assert all(not any(v.strip() for k,v in r.items() if k in ['signature','签名','signed_by']) for r in rows(62,'signoff.csv'))
 return dict(matrix=dict(collections.Counter(z['原状态'] for z in base)),visual_cells=len(v),visual_evaluations=sum(int(r['N']) for r in v),L1_reference=sum(int(r['reference_count']) for r in l),anti_control=anti['structure_eligible'],supervised=[3,2431],models_cal=len(s),m5_groups=len(set(r['group'] for r in a)),sequential_cells=len(nxt),paired_cells=len(vv),blind=len(y),empty_53=len(m),same_id=stats['eq']['tested'],archive=10547,claims=25,primary_rate_from_aggregate=118/2751)
if __name__=='__main__':
 out=result();print(out)
 if '--save' in sys.argv:path(64,'audit.json').write_text(json.dumps(out,indent=1),encoding='utf8')
 else:assert out==load(64,'audit.json')
