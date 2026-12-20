"""Choose RRWM's rejection threshold on the validation set — before any test inference.

Rules enforced here:

1. **Validation only.** It reads the ``purpose == 'validation'`` conditions and nothing else.
2. **Never on test.** The script refuses if any test prediction file already exists under
   ``--points``.
3. **Never re-chosen.** If ``RRWM_VALIDATION_FREEZE.json`` exists the script refuses, even
   with a different result.
4. **Rule from the manifest.** The rule (validation mean case edge F1, ties broken by the
   smaller tau) is read from the manifest and printed with the result.

    python -m point_benchmark.point_freeze \
        --points DIR --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from point_benchmark.point_inputs import load_point_input, load_score_map  # noqa: E402
from point_benchmark.point_matching import decode_soft, rrwm_soft  # noqa: E402
from point_benchmark.point_score import counts  # noqa: E402

TAU_GRID = (0.0, 0.25, 0.5)


def choose(points: Path):
    points = Path(points)
    manifest = json.loads((points / 'POINT_MANIFEST.json').read_text())
    validation = [c for c in manifest['cases'] if c['purpose'] == 'validation']
    if not validation:
        raise SystemExit(f'no validation conditions in {points / "POINT_MANIFEST.json"}')
    rows = []
    for case in validation:
        # Verified read: file sha256, embedded identity, and per-array digest all have to agree.
        arrays = load_point_input(points, case)
        truth = load_score_map(points, case)
        soft, _ = rrwm_soft(arrays['source'], arrays['target'])
        for tau in TAU_GRID:
            prediction = decode_soft(soft, None if tau == 0 else tau)
            rows.append(dict(case_id=case['case_id'], method=f'tau{tau:g}',
                             **counts(truth['GT'], prediction, truth['n_source'], truth['n_target'])))
    choices = [dict(tau=t, mean_F1=float(np.mean([r['F1'] for r in rows if r['method'] == f'tau{t:g}'])))
               for t in TAU_GRID]
    best = sorted(choices, key=lambda r: (-r['mean_F1'], r['tau']))[0]
    return dict(tau=best['tau'], validation_rows=rows, choices=choices,
                rule=manifest.get('validation_rule'),
                validation_cases=[c['case_id'] for c in validation],
                test_predictions_started=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--points', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f'refusing to choose a threshold twice: {args.out} already exists')
    stale = sorted((args.points / 'point_predictions').glob('**/*.json'))
    if stale:
        raise SystemExit(f'test predictions already exist under {args.points}/point_predictions '
                         f'({stale[0]}); the threshold must be chosen before any test inference')
    record = choose(args.points)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + '\n')
    print(f'validation rule: {record["rule"]}')
    for c in record['choices']:
        print(f'  tau={c["tau"]:<5g} mean case F1 = {c["mean_F1"]:.9f}')
    print(f'FROZEN TAU = {record["tau"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
