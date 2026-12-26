"""Audit model axes and run the official Open Images V2 frozen MetaGraph."""
import argparse
import base64
from datetime import datetime, timezone
from pathlib import Path
import tarfile
from time import perf_counter

from audit_common import digest, dump, load, oi_taxonomy, reachability, smoke_manifest, write_csv

PREFIX = 'oidv2-resnet_v1_101.ckpt'
MIRROR_SHA256 = '313f1f34e6a5af870f1d4f0750b41c5463be33e575a9008bfb5ef2a7b752e68f'


def verify_mirror(assets, out):
    import torch

    path = assets / 'QARC-NEXT-009/tresnet_l.pth'
    if digest(path) != MIRROR_SHA256:
        raise ValueError('mirror weight differs from the pinned LFS SHA-256')
    globals_found = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if set(globals_found) != {'argparse.Namespace'}:
        raise ValueError('unexpected mirror objects')
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(path, map_location='cpu', weights_only=True)
    axis = state['idx_to_class']
    target, _ = oi_taxonomy(assets)
    dump(out / 'mirror-rejection.json', dict(
        revision='a1f8febe3b9d6af9de19e23e75787c39c2119523',
        archive_sha256=MIRROR_SHA256,
        architecture=state['args'].model_name, epoch=state['epoch'],
        head_dims=list(state['model']['head.fc.FC.weight'].shape),
        mapped_numeric_only=sum(value.isdecimal() for value in axis.values()),
        mapped_to_official_oi_mid=len(set(axis.values()).intersection(target)),
        axis_examples=list(axis.items())[:4], official_mirror_equivalence=False,
        status='rejected: no source MID crosswalk bound to checkpoint; head differs from Model Zoo TResNet-M'))


def run(assets, out, axis_only):
    start = perf_counter()
    local = assets / 'QARC-NEXT-009'
    oid, links = oi_taxonomy(assets)
    axis = local / 'oidv2-mids.txt'
    ordered = axis.read_text(encoding='utf8').splitlines()
    if len(ordered) != 5000 or len(set(ordered)) != 5000 or not all(mid.startswith('/m/') or mid.startswith('/t/') for mid in ordered):
        raise ValueError('unexpected published checkpoint axis')
    indices = {mid: i for i, mid in enumerate(ordered)}
    common = [mid for mid in oid if mid in indices]
    common_set = set(common)
    kept = [(a, b) for a, b in links if a in common_set and b in common_set]
    _, topology = reachability(common, kept)
    write_csv(out / 'supervised-axis.csv', [dict(mid=mid, output_index=indices.get(mid), status='exact_mid' if mid in indices else 'missing') for mid in oid])
    archive = local / (PREFIX + '.tar.gz')
    if digest(archive, 'md5') != base64.b64decode('TCCAtrF1SEARAIY64xCzDw==').hex():
        raise ValueError('checkpoint differs from publisher HTTP metadata')
    summary = dict(model='official Open Images V2 ResNet V1 101', axis_sha256=digest(axis),
                   archive_sha256=digest(archive), source_output_classes=len(ordered),
                   graph_topology=topology, missing_mids=sorted(set(oid) - common_set),
                   unavailable_edges=[edge for edge in links if edge not in kept],
                   parent_rule='independent sigmoid heads; induce on available MIDs without contraction',
                   training='Open Images V2 image level annotations, verified preferred over machine labels; exact cross-version/duplicate exclusions not yet verified')
    dump(out / 'supervised-assets.json', summary)
    if axis_only:
        return

    import numpy as np
    import tensorflow as tf

    t0 = perf_counter()
    target = local / 'official-tf'
    target.mkdir(exist_ok=True)
    names = {PREFIX + suffix for suffix in ('.meta', '.index', '.data-00000-of-00001')}
    with tarfile.open(archive, 'r:gz') as stream:
        members = [entry for entry in stream.getmembers() if entry.name in names and entry.isfile()]
        if {entry.name for entry in members} != names or len(members) != len(names):
            raise ValueError('unexpected official checkpoint members')
        stream.extractall(target, members=members, filter='data')
    graph = tf.Graph()
    cfg = tf.compat.v1.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=4,
                                   inter_op_parallelism_threads=2)
    with graph.as_default(), tf.compat.v1.Session(config=cfg) as session:
        control = tf.compat.v1.train.import_meta_graph(str(target / (PREFIX + '.meta')), clear_devices=True)
        control.restore(session, str(target / PREFIX))
        raw = graph.get_tensor_by_name('input_values:0')
        scores = graph.get_tensor_by_name('multi_predictions:0')
        if scores.op.type != 'Sigmoid':
            raise ValueError('unexpected published scoring head')
        setup_seconds = perf_counter() - t0
        cohort = list(smoke_manifest(assets))
        vals = []
        infer = perf_counter()
        for key, path, sha in cohort:
            value = session.run(scores, feed_dict={raw: [path.read_bytes()]})
            if value.shape != (5000,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
                raise ValueError(f'invalid prediction axis or range for {key}')
            vals.append(value)
        infer_seconds = perf_counter() - infer
        repeated = session.run(scores, feed_dict={raw: [cohort[0][1].read_bytes()]})
    matrix = np.stack(vals)
    if not np.array_equal(repeated, matrix[0]):
        raise ValueError('official forward repeat differs')
    outfile = local / 'oidv2-old-100-native.npz'
    np.savez_compressed(outfile, ids=[row[0] for row in cohort], mids=ordered, scores=matrix)
    selected = matrix[:, [indices[mid] for mid in common]]
    nonconstant = (np.ptp(selected, axis=0) > 0).sum()
    by_edge = np.stack([matrix[:, indices[a]] - matrix[:, indices[b]] for a, b in kept], axis=1)
    receipt = dict(summary, completed=datetime.now(timezone.utc).isoformat(), images=len(cohort),
                   source_hashes=[dict(id=key, sha256=sha) for key, _, sha in cohort],
                   tensorflow=tf.__version__, provider='CPU', source_matrix_shape=list(matrix.shape),
                   locally_saved_scores_sha256=digest(outfile), nonconstant_covered_outputs=int(nonconstant),
                   nonidentical_edge_output_pairs=int(np.any(by_edge != 0, axis=0).sum()),
                   repeat_first_max_abs=0.0, setup_seconds=setup_seconds,
                   inference_seconds=infer_seconds, wall_seconds=perf_counter() - start)
    dump(out / 'supervised-forward.json', receipt)
    print(f'{matrix.shape[0]} images, {len(common)} covered MIDs, {len(kept)} publisher edges, {infer_seconds:.2f}s CPU')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--axis-only', action='store_true')
    parser.add_argument('--verify-mirror', action='store_true')
    args = parser.parse_args()
    if args.verify_mirror:
        verify_mirror(args.assets,args.out)
    else:
        run(args.assets, args.out, args.axis_only)
