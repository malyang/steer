"""Independent point correspondence counts, validation freeze and specimen units.

    python -m point_benchmark.point_score --output POINTS --report DIR --stage freeze|score
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from point_benchmark.util import atomic_json, csvwrite, read, sha  # noqa: E402


def counts(gt, pred, n, m):
    pairs = list(map(tuple, pred))
    if len(pairs) != len(set(pairs)) or any(not (0 <= i < n and 0 <= j < m) for i, j in pairs):
        raise ValueError('Duplicate/invalid predicted correspondence')
    if len({i for i, j in pairs}) != len(pairs) or len({j for i, j in pairs}) != len(pairs):
        raise ValueError('Expected one-to-one correspondence')
    g, p = set(map(tuple, gt)), set(pairs)
    tp, fp, fn = len(g & p), len(p - g), len(g - p)
    return dict(TP=tp, FP=fp, FN=fn, F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=['freeze', 'score'])
    a = p.parse_args()
    manifest = read(a.output / 'POINT_MANIFEST.json')
    rows = []
    if a.stage == 'freeze':
        if (a.output / 'RRWM_VALIDATION_FREEZE.json').exists():
            raise RuntimeError('Already frozen; no reselection')
        for case in manifest['cases']:
            if case['purpose'] != 'validation':
                continue
            gt = read(a.output / case['score_map'])
            raw = read(a.output / 'point_predictions' / 'rrwm' / (case['case_id'] + '.json'))
            if raw['status'] != 'complete':
                raise ValueError('Validation failed')
            for method, pred in raw['predictions'].items():
                rows.append(dict(case_id=case['case_id'], method=method,
                                 **counts(gt['GT'], pred, gt['n_source'], gt['n_target'])))
        choices = [dict(tau=t, mean_F1=float(np.mean([r['F1'] for r in rows
                                                      if r['method'] == f'tau{t:g}'])))
                   for t in [0., .25, .5]]
        tau = sorted(choices, key=lambda r: (-r['mean_F1'], r['tau']))[0]['tau']
        rec = dict(tau=tau, validation_rows=rows, choices=choices,
                   test_predictions_started=False, rule=manifest['validation_rule'])
        atomic_json(a.output / 'RRWM_VALIDATION_FREEZE.json', rec)
        atomic_json(a.report / 'RRWM_VALIDATION_FREEZE.json', rec)
        print('FROZEN TAU', tau, flush=True)
        return
    failures = []
    attempts = read(a.output / 'POINT_ATTEMPTS.json') \
        if (a.output / 'POINT_ATTEMPTS.json').exists() else {}
    for case in manifest['cases']:
        if case['purpose'] != 'test':
            continue
        gt = read(a.output / case['score_map'])
        if sha(a.output / case['score_map']) != case['score_map_sha256']:
            raise ValueError('GT sidecar changed')
        for family in ['rrwm', 'descriptors']:
            path = a.output / 'point_predictions' / attempts.get(family, family) / (case['case_id'] + '.json')
            if not path.exists():
                failures.append(dict(case_id=case['case_id'], family=family, status='missing'))
                continue
            raw = read(path)
            if raw['status'] != 'complete':
                failures.append(dict(case_id=case['case_id'], family=family, status=raw['status']))
                continue
            for method, pred in raw['predictions'].items():
                rows.append({k: v for k, v in case.items() if k not in ['input', 'score_map']}
                            | dict(method=method, status='complete',
                                   **counts(gt['GT'], pred, gt['n_source'], gt['n_target']),
                                   wall_seconds_family=raw['wall_seconds_match'],
                                   source_prediction_sha256=sha(path),
                                   executed_code_sha256=raw['identity']['code_sha256'],
                                   statistical_unit=case.get('pair_id', case['dataset'])))
                dest = a.report / 'POINT_PREDICTIONS' / method / (case['case_id'] + '.json')
                dest.parent.mkdir(exist_ok=True, parents=True)
                atomic_json(dest, dict(case_id=case['case_id'], method=method, prediction=pred,
                                       input_sha256=case['input_sha256'],
                                       source_sha256=sha(path)))
    csvwrite(a.report / 'POINT_PER_CASE.csv', rows)
    csvwrite(a.report / 'POINT_FAILURES.csv', failures)
    summary = []
    for dataset in ['cmu_hotel', 'chui_fish', 'plethodon']:
        for method in sorted({r['method'] for r in rows}):
            ss = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
            planned = sum(c['purpose'] == 'test' and c['dataset'] == dataset
                          for c in manifest['cases'])
            if len(ss) != planned:
                summary.append(dict(dataset=dataset, method=method, status='incomplete',
                                    planned=planned, complete=len(ss)))
                continue
            tp, fp, fn = [sum(r[k] for r in ss) for k in ['TP', 'FP', 'FN']]
            summary.append(dict(dataset=dataset, method=method, status='complete',
                                planned=planned, complete=len(ss), TP=tp, FP=fp, FN=fn,
                                pooled_F1=2 * tp / (2 * tp + fp + fn),
                                mean_case_F1=float(np.mean([r['F1'] for r in ss])),
                                unit=('20 disjoint specimen pairs' if dataset == 'plethodon'
                                      else 'one physical sequence/base shape with repeated conditions')))
    csvwrite(a.report / 'POINT_SUMMARY.csv', summary)
    unit = []
    for pair in manifest['pairing']:
        for method in sorted({r['method'] for r in rows}):
            ss = [r for r in rows if r.get('pair_id') == pair['pair_id'] and r['method'] == method]
            if len(ss) != 15:
                raise ValueError('Missing specimen-pair conditions')
            unit.append(dict(pair_id=pair['pair_id'], method=method, conditions=15,
                             mean_F1=float(np.mean([r['F1'] for r in ss]))))
    csvwrite(a.report / 'SHAPE_PER_PAIR.csv', unit)
    conditions = []
    for method in sorted({r['method'] for r in rows}):
        for ang in [0, 45, 90, 135, 180]:
            for ds, dt in [(0, 0), (2, 0), (2, 2)]:
                ss = [r for r in rows if r['dataset'] == 'plethodon' and r['method'] == method
                      and r['angle'] == ang and r['delete_source'] == ds
                      and r['delete_target'] == dt]
                conditions.append(dict(method=method, angle=ang, delete_source=ds,
                                       delete_target=dt, object_pairs=len(ss),
                                       mean_F1=float(np.mean([r['F1'] for r in ss]))))
    csvwrite(a.report / 'SHAPE_BY_CONDITION.csv', conditions)
    print('POINT SCORING', len(rows), 'case-method rows;', len(failures), 'failures', flush=True)


if __name__ == '__main__':
    main()
