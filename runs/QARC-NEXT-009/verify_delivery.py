"""Check cross-artifact consistency without reopening the official test queue."""
import argparse
from pathlib import Path
import subprocess

from audit_common import REPO, evidence, load, read_csv

SOURCES = {
    '003/full': ('003','diagnostic.csv','revised'),
    '003/siglip-checks': ('003','diagnostic.csv','revised'),
    '006/evidence': ('006','image-cells.csv','independent_standardized'),
    '007B/evidence': ('007B','cells.csv','corrected'),
}


def verify(out):
    written = list(read_csv(out/'table2b.csv'))
    counts = lambda row: tuple(int(row[k]) for k in ('N','D','K'))
    for row in written:
        if row['scope'] == 'unique any budget':
            continue
        run, file, preferred = SOURCES[row['source']]
        selection = [r for r in read_csv(evidence(run)/file)
                     if (r['model'],r['k'],float(r['tau'])) == (row['model'],'4',float(row['scope']))]
        if run == '003':
            selection = [r for r in selection if r['view']==preferred and r['family']==row['query_family']]
        if run == '006':
            selection = [r for r in selection if r['map']==preferred and r['track']=='own']
        if run == '007B':
            selection = [r for r in selection if r['semantics']==preferred and r['mapping']==row['mapping']]
        if len(selection)!=1 or counts(selection[0])!=counts(row):
            raise ValueError(f'archived published counts differ for {row}')
    for row in written:
        if sum(int(row[k]) for k in ('K_antichain','K_chain','K_mixed'))!=int(row['K']):
            raise ValueError('topology does not partition K')
    top = list(read_csv(out/'table2b-topology.csv'))
    keys = ('dataset','model','mapping','query_family','source','scope')
    for row in written:
        matching = [r for r in top if all(r[k]==row[k] for k in keys)]
        if tuple(sum(int(r[k]) for r in matching) for k in ('N','D','K'))!=counts(row):
            raise ValueError('external shared-node strata do not partition the cohort')
    l1 = list(read_csv(out/'table5-l1.csv'))
    for r in l1:
        n, d, k = counts(r)
        if (sum(int(r[key]) for key in ('within','over','infeasible','uncertain'))!=n or
            int(r['finite_strict_over_in_D'])+int(r['infeasible_in_D'])!=k or
            not 0<=k<=d<=n or int(r['uncertain'])!=0):
            raise ValueError('invalid Table 5 decision accounting')
    failures = load(out/'table5-certificate-failures.json')
    anti = load(out/'table2a-antichain-preflight.json')
    if failures or len(anti)!=300 or not all(r['pass_check'] for r in anti):
        raise ValueError('independent checkout audit failed')
    coverage = list(read_csv(out/'coverage.csv'))
    missing = [r for r in coverage if r['status']=='missing' and r['estimated_evaluations']]
    totals = len(missing),sum(int(r['estimated_evaluations']) for r in missing)
    if totals!=(113,400876):
        raise ValueError(f'candidate counting changed: {totals}')
    supported = load(out/'supervised-forward.json')
    supervised_topology = supported['graph_topology']
    if supported['source_matrix_shape'] != [100,5000] or (supervised_topology['nodes'],supervised_topology['edges']) != (545,491):
        raise ValueError('unexpected supervised preflight scope')
    if load(out/'fsd-metadata-audit.json')['raw_eval_media_accessed']!=0:
        raise ValueError('unexpected raw eval media')
    subprocess.run(['git','diff','--exit-code','51352e0','--','runs/QARC-NEXT-007','paper/MAKE-sections-5-6-zh.md'],
                   cwd=REPO,check=True)
    print(f'PASS: {len(written)} topology rows, {len(l1)} L1 cells, {len(anti)} anti-4 cases, {totals[0]} scoped gaps and frozen tree')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    verify(p.parse_args().out)
