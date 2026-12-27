"""Locked analysis definitions and construction of the complete grid."""
import itertools
import json

TAUS=(.20,.15,.30)
MODELS={'OI':('vit','siglip','oidv2'),'COCO':('vit','rn50','siglip'),'FSD':('ast',)}
RECIPES={
 'cos_raw_equal':('cosine','[-1,1]','raw budget equals twice the frozen affine budget'),
 'cos_raw_numeric':('cosine','[-1,1]','same numeric epsilon and tau in the original domain'),
 'affine':('cosine','[0,1]','fixed (cos+1)/2'),
 'native':('logits','[0,1]','sigmoid at unit scale; no fitting'),
 'fivefold':('OI logits, COCO cosine, AST logits','[0,1]','population moments; existing OI folds, deterministic fit-only folds otherwise'),
 'platt':('logits','[0,1]','pooled explicit labels only; same OI training folds; 30 per sign minimum'),
 'independent':('OI and AST logits, COCO cosine','[0,1]','clean 1000 visual / 100 audio development units'),
 'platt_independent':('logits','[0,1]','independent clean 1000; same explicit-label rule'),
}
SEED=20261228
TIME_LIMIT=21600
FINAL_RESERVE=1800
ORIGIN='https://github.com/lym2128094758/QARC-MAKE-Research.git'
BASE='d1944c5'
TARGET='runs/QARC-LONG-001'


def plan():
    grid=[]
    for ds,models in MODELS.items():
        for model,recipe,track,tau in itertools.product(models,RECIPES,('fixed','own'),TAUS):
            why=''
            if recipe in ('cos_raw_equal','cos_raw_numeric','affine') and model in ('oidv2','ast'):
                why='模型无原生余弦'
            if recipe.startswith('platt') and ds in ('COCO','FSD'):
                why='现有标签无独立明确负标签'
            source,domain,method=RECIPES[recipe]
            grid.append(dict(dataset=ds,model=model,recipe=recipe,track=track,tau=tau,source=source,
                 domain=domain,method=method,reason=why,allocated={'OI':3000,'COCO':3998,'FSD':219}[ds]))
    return dict(mode='exploratory-after-observation',runner_revision=2,epsilon=.10,delta_L0=1,primary_tau=.20,
         primary_query='fixed ViT cosine top-4 on each visual graph; locked AST top-4 on FSD',
         tie='descending score then original MID',unique='unit plus sorted query; budgets not independent',
         bootstrap=dict(seed=SEED,repeats=2000,unit='image or admitted recording group, shared draw across budgets'),
         validation='all positives plus up to 100 hash-ordered nonpositives per cell; all audio masks',
         fit_only_fivefold='hash sort fit unit with fixed seed, rank modulo five; average five sigmoid maps on untouched evaluation; never fit evaluation audio or COCO',
         numeric='int64 grid SCALE=25*2^40; raw maps use exact affine coordinates with native-scale epsilon/tau divided by two; equality control uses doubled raw budgets',
         time_budget_seconds=TIME_LIMIT,reserve_seconds=FINAL_RESERVE,
         audio='36 nodes, 27 official edges; baseline plus each one-edge deletion plus Water-Rain and Rain-Raindrop together',
         grid=grid)


def cells(ds,model,tier=None):
    return [c for c in plan()['grid'] if (c['dataset'],c['model'])==(ds,model)
            and (tier is None or ((c['track']=='fixed' and c['tau']==.20)==(tier=='primary')))]


if __name__=='__main__':
    print(json.dumps(plan(),indent=2,ensure_ascii=False))
