"""Real point-set rerun: from verified point inputs to per-case result rows.

This is a raw-data rerun: it reads the per-case coordinate arrays from
``POINT_MANIFEST.json`` + ``point_inputs/*.npz``, runs the matchers, and scores
against the GT sidecars. It never reads a stored prediction, and it needs no
model weights — the Fourier--Bessel descriptor and RRWM arms are
analytic/optimisation methods.

    python -m point_benchmark.point_rerun \
        --points DIR --repo REPO --out FILE [--families descriptors rrwm]

Output rows have fields ``case, dataset, method, TP, FP, FN, F1``. Aggregation
(mean_case_F1, pair_equal_F1, pooled_F1) is in ``point_table``.

Environment note: the RRWM arm requires ``pygmtools`` 0.6.0; the descriptor arm
requires ``torch``. They can be run separately and their rows merged, which is
why ``--families`` selects a subset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from point_benchmark.point_inputs import load_point_input, load_score_map  # noqa: E402
from point_benchmark.point_matching import (  # noqa: E402
    decode_soft, descriptor_matches, rrwm_soft)
from point_benchmark.point_score import counts  # noqa: E402

DATASETS = ('cmu_hotel', 'plethodon', 'chui_fish')


def run(points, repo, out, families=('descriptors',), datasets=DATASETS, limit=None):
    points = Path(points)
    manifest = json.loads((points / 'POINT_MANIFEST.json').read_text())
    cases = [c for c in manifest['cases']
             if c['purpose'] == 'test' and c['dataset'] in datasets]
    if limit:
        cases = cases[:limit]
    if not cases:
        raise SystemExit('POINT_MANIFEST has no test cases for ' + ', '.join(datasets))
    tau = None
    freeze = points / 'RRWM_VALIDATION_FREEZE.json'
    if 'rrwm' in families:
        if not freeze.is_file():
            raise SystemExit('the RRWM arm needs a validation freeze: ' + str(freeze))
        tau = json.loads(freeze.read_text())['tau']
    rows, started = [], time.monotonic()
    for index, case in enumerate(cases):
        # Verified read (file sha256 + embedded identity + per-array digest).
        arrays = load_point_input(points, case)
        truth = load_score_map(points, case)
        predictions = {}
        if 'descriptors' in families:
            predictions.update(descriptor_matches(arrays['source'], arrays['target'], repo)[0])
        if 'rrwm' in families:
            soft, _ = rrwm_soft(arrays['source'], arrays['target'])
            predictions['RRWM_maximalH'] = decode_soft(soft)
            predictions['RRWM_partialH'] = decode_soft(soft, tau)
        for method, prediction in predictions.items():
            rows.append(dict(case=case['case_id'], dataset=case['dataset'], method=method,
                             **counts(truth['GT'], prediction, truth['n_source'],
                                      truth['n_target'])))
        if (index + 1) % 100 == 0:
            print(f'{index + 1}/{len(cases)} cases, {time.monotonic() - started:.0f}s', flush=True)
    value = dict(schema='point-rerun/1', families=list(families), datasets=list(datasets),
                 cases=len(cases), rrwm_tau=tau,
                 point_manifest_sha256=hashlib.sha256(
                     (points / 'POINT_MANIFEST.json').read_bytes()).hexdigest(),
                 rows=rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(value, indent=1) + '\n')
    print(f'wrote {out}: {len(rows)} rows over {len(cases)} cases')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--families', nargs='+', default=['descriptors'],
                        choices=['descriptors', 'rrwm'])
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run(args.points, str(args.repo), args.out, tuple(args.families),
        tuple(args.datasets), args.limit)


if __name__ == '__main__':
    main()
