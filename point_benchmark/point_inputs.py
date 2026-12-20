"""Read a point-input ``.npz`` and verify it before handing the arrays to any method.

This module is the one place that reads point inputs, and it fails closed on
three things:

  1. the file's sha256 matches the manifest's ``input_sha256``;
  2. the embedded identity matches the case we asked for;
  3. the embedded per-array digest matches the array (shape + dtype + bytes).

A tampered array that also has its outer manifest digest refreshed still fails
(3), because (3) is computed from the array bytes themselves.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def array_sha(x):
    """The digest the writer must record and the reader must verify.

    Hashes ``str(shape) + dtype.str + bytes`` so the writer and the reader agree.
    """
    x = np.ascontiguousarray(x)
    return hashlib.sha256(str(x.shape).encode() + x.dtype.str.encode() + x.tobytes()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_point_input(points_dir, case):
    """Return ``{'source': ..., 'target': ...}`` for one manifest case, or raise.

    ``case`` is the manifest entry, so identity is compared against what the manifest claims,
    not against whatever the file says about itself.
    """
    points_dir = Path(points_dir)
    path = points_dir / case['input']

    if not path.is_file():
        raise ValueError(f"{case.get('case_id')}: input missing: {path}")

    recorded = case.get('input_sha256')
    # A missing digest is not "unknown, proceed" -- it is a manifest that cannot vouch for the
    # file. Skipping the check there is how the original defect could hide.
    if not recorded:
        raise ValueError(f"{case.get('case_id')}: manifest records no input_sha256")
    actual = sha_file(path)
    if actual != recorded:
        raise ValueError(f"{case.get('case_id')}: file sha256 {actual} != manifest {recorded}")

    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {'_meta', 'source', 'target'}:
            raise ValueError(f"{case.get('case_id')}: input must carry _meta/source/target only, "
                             f"got {sorted(z.files)}")
        meta = json.loads(str(z['_meta'].item()))
        arrays = {k: np.array(z[k], copy=True) for k in ('source', 'target')}

    identity = meta.get('identity') or {}
    if identity.get('case_id') != case.get('case_id'):
        raise ValueError(f"{case.get('case_id')}: embedded identity is "
                         f"{identity.get('case_id')!r}")
    for field in ('dataset', 'purpose'):
        if field in case and identity.get(field) != case[field]:
            raise ValueError(f"{case.get('case_id')}: embedded {field} is "
                             f"{identity.get(field)!r}, manifest says {case[field]!r}")

    payload = meta.get('payload') or {}
    for name, array in arrays.items():
        want = payload.get(name)
        if want is None:
            raise ValueError(f"{case.get('case_id')}: no embedded digest for {name}")
        got = array_sha(array)
        if got != want:
            raise ValueError(f"{case.get('case_id')}: {name} digest {got} != embedded {want}")

    for name, array in arrays.items():
        expected_shape = case.get(f'n_{name}', case.get('n_' + name))
        if expected_shape is not None and len(array) != int(expected_shape):
            raise ValueError(f"{case.get('case_id')}: {name} has {len(array)} points, "
                             f"manifest says {expected_shape}")

    return arrays


def load_score_map(points_dir, case):
    """Return the GT sidecar for one case, after verifying it the same way.

    The scoring side is as load-bearing as the input side: a score map swapped
    after the fact would change every TP/FP/FN downstream while the inputs still
    verify. A manifest that does not record the digest is refused, not trusted.
    """
    points_dir = Path(points_dir)
    rel = case.get('score_map')
    if not rel:
        raise ValueError(f"{case.get('case_id')}: manifest records no score_map")
    path = points_dir / rel
    if not path.is_file():
        raise ValueError(f"{case.get('case_id')}: score map missing: {path}")
    recorded = case.get('score_map_sha256')
    if not recorded:
        raise ValueError(f"{case.get('case_id')}: manifest records no score_map_sha256")
    actual = sha_file(path)
    if actual != recorded:
        raise ValueError(f"{case.get('case_id')}: score map sha256 {actual} != manifest {recorded}")
    truth = json.loads(path.read_text())
    if 'GT' not in truth:
        raise ValueError(f"{case.get('case_id')}: score map carries no GT")
    # A score map has no embedded digest of its own, so refreshing the outer hash
    # would make a swapped sidecar verify. Cross-check it against what the manifest
    # already pins: the point counts on both sides.
    for field in ('n_source', 'n_target'):
        if field in case and field in truth and int(truth[field]) != int(case[field]):
            raise ValueError(f"{case.get('case_id')}: score map {field}={truth[field]} but the "
                             f"manifest pins {case[field]}")
        if field in case and field not in truth:
            raise ValueError(f"{case.get('case_id')}: score map omits {field}")
    return truth
