"""Verify a short PadChest hierarchy candidate against the publisher's Appendix A.1.1."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN.parent/'QARC-NEXT-009'))
from audit_common import digest, dump, reachability, write_csv

CHEXZERO='5c341db0fe0db2f663a2c136c7120a8b303f1d11'
# Reviewed, explicit direct lines in Appendix A.1.1. 1-based source PDF pages from v1.
PAIRS={
    27:[('calcified adenopathy','calcified mediastinal adenopathy'),
        ('granuloma','calcified granuloma'),('adenopathy','calcified adenopathy'),
        ('nodule','multiple nodules'),('pneumothorax','hydropneumothorax')],
    28:[('interstitial pattern','reticular interstitial pattern'),
        ('interstitial pattern','reticulonodular interstitial pattern'),
        ('atelectasis','total atelectasis'),('atelectasis','lobar atelectasis'),
        ('atelectasis','segmental atelectasis'),('atelectasis','laminar atelectasis'),
        ('atelectasis','round atelectasis'),('atelectasis','atelectasis basal'),
        ('pleural thickening','apical pleural thickening'),
        ('pleural thickening','calcified pleural thickening'),
        ('pleural plaques','calcified pleural plaques'),
        ('pleural effusion','loculated pleural effusion'),
        ('pleural effusion','hydropneumothorax')],
    29:[('fracture','clavicle fracture'),('fracture','humeral fracture'),
        ('fracture','vertebral fracture'),('fracture','rib fracture'),
        ('rib fracture','callus rib fracture')],
}

ROW=re.compile(r'^( *)([a-z][^\[\n]+?)\s*\[(?:CUI:(C\d+)(?:,\s*)?)?(?:counts:(\d+)(?:,\s*(\d+))?)?\]\s*$')


def verify_pairs(pdf):
    edges=[]
    id_by_term={}
    for page,pairs in PAIRS.items():
        text=subprocess.check_output(['pdftotext','-enc','UTF-8','-f',str(page),'-l',str(page),
                                      '-layout',str(pdf),'-']).decode('utf8')
        prior=[]
        observed=[]
        for line in text.splitlines():
            match=ROW.fullmatch(line)
            if not match:
                continue
            indent, term, cui, count, total=match.groups()
            depth=len(indent)
            while prior and prior[-1][0]>=depth:
                prior.pop()
            if prior:
                observed.append((prior[-1][1],term,cui,int(count) if count else None))
            prior.append((depth,term))
            if cui:
                id_by_term.setdefault(term,set()).add(cui)
        for a,b in pairs:
            found=[row for row in observed if row[:2]==(a,b)]
            if len(found)!=1:
                raise ValueError(f'publisher text nesting missing/ambiguous: {page} {a} -> {b}')
            edges.append(dict(parent=a,child=b,pdf_page=page,published_direct_child_study_count=found[0][3]))
    for row in edges:
        for key in ('parent','child'):
            ids=id_by_term.get(row[key],set())
            row[key+'_cui']=' or '.join(sorted(ids))
            row[key+'_key_policy']='manual term + dataset edition' if not ids else (
                'ambiguity, need released annotation keys' if len(ids)>1 else 'CUI mapped on this page set')
    return edges


def run(assets,out):
    root=assets/RUN.name
    source=root/'padchest-1901.07441v1.pdf'
    rows=verify_pairs(source)
    axis=sorted({r[k] for r in rows for k in ('parent','child')})
    _,topology=reachability(axis,[(r['parent'],r['child']) for r in rows])
    page=root/'padchest-source.html'
    terms=root/'padchest-agreement.html'
    card=root/'chexzero-readme.md'
    notebook=root/'chexzero-zero-shot.ipynb'
    required_content={
        page:['PADCHEST Dataset Research Use Agreement','1FAIpQLSe3GiDMkTt9maCNpqmvyaowc0RK6pCW42-7OzbGQkla1mY4bQ'],
        terms:['research purposes only'],
        card:['Model checkpoints of CheXzero pre-trained on MIMIC-CXR','request access to PadChest'],
        notebook:['run_softmax_eval','cxr_labels','cxr_pair_template'],
    }
    for file,tokens in required_content.items():
        contents=file.read_text(encoding='utf8')
        if not all(token in contents for token in tokens):
            raise ValueError(f'unexpected contents in {file.name}')
    write_csv(out/'padchest-edge-preflight.csv',rows)
    dump(out/'padchest-preflight.json',dict(
        scope='publisher PDF label hierarchy and model source inspection',
        input_sha256={file.name:digest(file) for file in (*required_content,source)},
        source='https://arxiv.org/abs/1901.07441v1',candidate_graph=topology,
        candidate_edges_with_known_child_study_counts=sum(r['published_direct_child_study_count'] is not None for r in rows),
        count_scope='all published study reports, mixed manual/automatic; no split-level counts available',
        access='BIMCV research use terms and request form verified; no submission and no patient data accessed',
        model_candidate={'name':'CheXzero','ref':CHEXZERO,'declared_train':'MIMIC-CXR',
                         'head':'text-conditioned per-label positive/negative comparisons',
                         'verification':'source reviewed; no weights or forward test',
                         'leakage':'PadChest evaluated in prior study; re-use requires independent locked split and no prompt tuning'},
        still_needed=['institutional dataset access', 'human annotation split and patient-level dedup',
                      'signed official taxonomy axis, prompts and a paired score-coverage test'],
        ready_for_formal=False))
    print(f'PadChest published template: {len(axis)} terms, {len(rows)} source edges; images accessed 0.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('assets','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    args=p.parse_args()
    run(args.assets,args.out)
