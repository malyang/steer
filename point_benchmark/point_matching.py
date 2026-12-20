"""Geometric RRWM and descriptor controls on point sets.

Two prediction families are provided:

* ``rrwm``: Reweighted Random Walk Matching via ``pygmtools`` 0.6.0 (numpy backend).
* ``descriptors``: the Fourier--Bessel steerable descriptor and a Zernike-moment
  control, both decoded with the same partial Hungarian assignment.

Run as a script (``python -m point_benchmark.point_matching ...``) to evaluate
one family over a point-input directory produced by ``point_inputs_build``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial.distance import cdist

from point_benchmark.util import atomic_json, load_npz, sha, terminal

PRESET_PATH = ROOT / 'configs' / 'point_preset.json'


def affinity(source, target):
    from src.graph_matching_baselines import _geometry_affinity
    K, node, c1, c2, sigma = _geometry_affinity(source, target)
    return K, node, sigma


def rrwm_soft(source, target):
    import pygmtools as pygm
    if pygm.__version__ != '0.6.0':
        raise ValueError('RRWM requires pygmtools 0.6.0')
    n, m = len(source), len(target)
    if not n or not m:
        return np.zeros((n, m)), dict(version=pygm.__version__, empty=True)
    K, node, sigma = affinity(source, target)
    X = pygm.rrwm(K, n1=n, n2=m, max_iter=50, sk_iter=20, alpha=.2, beta=30, backend='numpy')
    if X.shape != (n, m) or not np.isfinite(X).all():
        raise ValueError('Invalid RRWM output')
    return X, dict(version=pygm.__version__, sigma=sigma, affinity_entries=int(K.size),
                   index='i+n1*a', max_iter=50, sk_iter=20, alpha=.2, beta=30,
                   native_rejection=False)


def decode_soft(X, tau=None):
    import pygmtools as pygm
    n, m = X.shape
    if not n or not m:
        return []
    score = np.asarray(X) * np.sqrt(n * m)
    kwargs = {} if tau is None else dict(unmatch1=np.full(n, tau / 2),
                                         unmatch2=np.full(m, tau / 2))
    out = pygm.hungarian(score, n1=n, n2=m, backend='numpy', **kwargs)
    # Do not convert an unmatched all-zero row into column 0.
    return [list(map(int, e)) for e in np.argwhere(out > .5)]


def prediction_guard(root):
    """Audit hook that denies any read under ``score_maps`` or ``reference``."""
    forbidden = [Path(root).resolve() / 'score_maps', Path(root).resolve() / 'reference']

    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if any(path.is_relative_to(p) for p in forbidden):
                raise PermissionError('Point matcher cannot read GT/reference')
    return guard


def descriptor_matches(source, target, repo=None):
    import torch
    from src.gpu_fourier_bessel import (FBEncoderConfig, TorchFourierBesselEncoder,
                                        shared_base_radius)
    from src.steerable_assignment import (SteerableAssignmentConfig, match_steerable,
                                          _scale_cost)
    from src.zernike_features import zernike_features_batch
    from src.matching import match_partial_hungarian
    preset_path = Path(repo) / 'configs' / 'point_preset.json' if repo else PRESET_PATH
    preset = json.loads(preset_path.read_text())
    ec = FBEncoderConfig(**preset['encoder_config'])
    mc = SteerableAssignmentConfig(**dict(
        preset['matcher_config'], alpha_feature=1., allow_unmatched=True,
        unmatched_source_cost=.85, unmatched_target_cost=.85, candidate_topk=0,
        return_curve=False))
    if not len(source) or not len(target):
        return dict(SteerFB_sharedH=[], ZM_sharedH=[]), dict(empty=True)
    encoder = TorchFourierBesselEncoder(ec, device='cpu')
    radius = shared_base_radius(source, target, k=ec.radius_knn,
                                multiplier=ec.radius_multiplier)
    a = encoder.encode(source, base_radius=radius)
    b = encoder.encode(target, base_radius=radius)
    fb = match_steerable(source, target, a.coefficients, b.coefficients, a.orders, mc)

    def zm(points):
        blocks = []
        for scale in ec.scales:
            z = zernike_features_batch(points, n_max=8, R_max=radius * scale)
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), ec.eps)
            blocks.append(z)
        return np.concatenate(blocks, axis=1)

    cost = cdist(zm(source), zm(target))
    cost = _scale_cost(torch.as_tensor(cost), 'p95', mc.eps).numpy()
    zm_matches = match_partial_hungarian(cost, unmatched_source_cost=.85,
                                         unmatched_target_cost=.85)
    return dict(
        SteerFB_sharedH=[list(map(int, x)) for x in fb.matches],
        ZM_sharedH=[list(map(int, x)) for x in zm_matches],
    ), dict(
        radius=radius, scales=list(ec.scales), FB_channels=int(a.coefficients.shape[1]),
        ZM_channels=int(zm(source).shape[1]), theta=fb.theta_rad,
        assignment='same partial Hungarian, endpoint cost .85 each',
        normalization='positive p95',
        ZM_identity='n_max=8 magnitude moments, shared support over 3 scales, per-scale L2',
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--points', required=True, type=Path, help='point-input directory')
    p.add_argument('--repo', default=ROOT, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--family', required=True, choices=['rrwm', 'descriptors'])
    p.add_argument('--group', required=True, choices=['validation', 'test'])
    p.add_argument('--attempt', default='initial')
    a = p.parse_args()
    manifest = json.loads((a.points / 'POINT_MANIFEST.json').read_text())
    root = a.output.resolve()
    rows = [r for r in manifest['cases'] if r['purpose'] == a.group]
    sys.addaudithook(prediction_guard(root))
    try:
        (root / 'score_maps' / 'probe.json').read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError('Point annotation guard inactive')
    active = json.loads((root / 'POINT_ATTEMPTS.json').read_text()) \
        if (root / 'POINT_ATTEMPTS.json').exists() else {}
    directory = a.family if a.attempt == 'initial' else a.family + '_' + a.attempt
    active[a.family] = directory
    atomic_json(root / 'POINT_ATTEMPTS.json', active)
    tau = None
    if a.family == 'rrwm' and a.group == 'test':
        tau = json.loads((root / 'RRWM_VALIDATION_FREEZE.json').read_text())['tau']
    for case in rows:
        dest = root / 'point_predictions' / directory / (case['case_id'] + '.json')
        ident = dict(
            case_id=case['case_id'], input_sha256=case['input_sha256'], family=a.family,
            code_sha256=sha(__file__),
            affinity_source_sha256=sha(a.repo / 'src' / 'graph_matching_baselines.py'),
            tau=tau,
            implementation=('pygmtools 0.6.0 numpy' if a.family == 'rrwm'
                            else 'Fourier-Bessel encoder / shared partial Hungarian'),
        )

        def one(case=case):
            path = a.points / case['input']
            if sha(path) != case['input_sha256']:
                raise ValueError('Point input changed')
            arrays, _ = load_npz(path)
            if set(arrays) != {'source', 'target'}:
                raise ValueError('Inference input must contain only coordinates')
            s, t = arrays['source'], arrays['target']
            start = time.monotonic()
            if a.family == 'rrwm':
                X, meta = rrwm_soft(s, t)
                pred = ({'RRWM_maximalH': decode_soft(X), 'RRWM_partialH': decode_soft(X, tau)}
                        if tau is not None
                        else {f'tau{v:g}': decode_soft(X, v) for v in [0., .25, .5]})
            else:
                pred, meta = descriptor_matches(s, t, a.repo)
            return dict(predictions=pred, method_identity=meta,
                        wall_seconds_match=time.monotonic() - start,
                        annotation_access_denied=True)

        terminal(dest, ident, dict(planned_cases=1, dataset=case['dataset']), one)
        print('POINT', a.family, case['case_id'], flush=True)


if __name__ == '__main__':
    main()
