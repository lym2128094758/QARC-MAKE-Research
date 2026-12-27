"""Bind source and inputs without walking any formal test directory."""
import sys, os, json, subprocess, hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
R=H.parents[1]
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
BASE='1c9e61cf27cec8499996d8667cc74282fe79cf87'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def snapshot():
    paths=['public-rebuild-v1/papers/bbox_labels_600_hierarchy.json','public-rebuild-v1/labels.npz',
           'public-rebuild-v1/predictions/vit-full/scores.npz','QARC-NEXT-003/siglip-full/scores.npz',
           'QARC-NEXT-006/labels.npz']
    paths += ['QARC-NEXT-006/'+m+'-full/scores.npz' for m in ['siglip','vit']]
    paths += ['QARC-NEXT-010/'+m+'/scores.npz' for m in ['resnet-old','resnet-fit','coco-siglip-analysis','coco-siglip-fit']]
    paths += ['QARC-NEXT-007B/'+m+'-'+t+'/scores.npz' for m in ('vit','rn50') for t in ('fit','analysis')]
    paths += ['QARC-NEXT-010/coco-siglip-fit/'+t+'.json' for t in ['parameters','summary']]
    paths += ['QARC-NEXT-010/coco-siglip-analysis/summary.json']
    paths += [p.relative_to(A).as_posix() for p in (A/'QARC-NEXT-010/audio-scored').glob('*.npz')]
    runs=['QARC-NEXT-'+v for v in ('002','003','006','007B','008','009','010','011','013')]+['QARC-LONG-001']
    def git(*args):
        return subprocess.check_output(['git','-C',str(R),*args]).decode().strip()
    trees={v:git('rev-parse',BASE+':runs/'+v) for v in runs}
    if git('status','--porcelain','--',*['runs/'+v for v in runs]) or any(git('rev-parse','HEAD:runs/'+v)!=h for v,h in trees.items()):
        raise ValueError('input Git tree changed')
    return dict(base=BASE,git_trees=trees,assets_sha256={x:sha(A/x) for x in sorted(paths)},scope_sha256=sha(H/'scope.md'))
def check():
    if snapshot()!=json.loads((H/'inputs.json').read_bytes()):
        raise ValueError('input snapshot mismatch')
if __name__=='__main__':
    target=H/'inputs.json'
    if target.exists():
        check()
    else:
        target.write_bytes((json.dumps(snapshot(),indent=2)+'\n').encode())
    print('Input manifest verified',sha(target))
