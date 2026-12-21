"""Aggregate per-case point results into a per-(dataset, method) table.

For each (dataset, method) the table reports:

  mean_case_F1   the unweighted mean of the per-condition F1
  pooled_F1      F1 computed from summed TP/FP/FN
  pair_equal_F1  only for Plethodon: the 20 specimen pairs weighted equally (each pair's
                 conditions averaged first, then the pairs averaged) — a different estimand
                 from mean_case_F1, which weights every condition equally

Keeping the aggregation separate from the matcher is deliberate: a mismatch can then be
attributed to one or the other, and the aggregation can be re-run without repeating inference.

    python -m point_benchmark.point_table \
        --points DIR --rows DIR --out FILE [--reference CSV]

``--reference`` compares against a reference CSV and exits non-zero on any count
or value mismatch.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOL = 1e-12


def load_rows(rows_dir: Path):
    rows, sources = [], {}
    for name in ('descriptor_rows.json', 'rrwm_rows.json'):
        p = Path(rows_dir) / name
        if not p.is_file():
            continue
        payload = json.loads(p.read_text())
        rows.extend(payload['rows'])
        sources[name] = dict(cases=payload.get('cases'), families=payload.get('families'))
    if not rows:
        raise FileNotFoundError(f'no per-case rows in {rows_dir} '
                                '(expected descriptor_rows.json or rrwm_rows.json)')
    return rows, sources


def aggregate(rows, points_dir: Path):
    """Group by (dataset, method) and compute the three columns."""
    manifest = json.loads((Path(points_dir) / 'POINT_MANIFEST.json').read_text())
    pair_of = {c['case_id']: c.get('pair_id') for c in manifest['cases'] if c.get('pair_id')}
    planned = defaultdict(int)
    for case in manifest['cases']:
        if case['purpose'] == 'test':
            planned[case['dataset']] += 1
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['dataset'], r['method'])].append(r)
    table = []
    for (dataset, method), rs in sorted(grouped.items()):
        n = len(rs)
        tp = sum(r['TP'] for r in rs)
        fp = sum(r['FP'] for r in rs)
        fn = sum(r['FN'] for r in rs)
        f1s = [r['F1'] for r in rs]
        entry = dict(dataset=dataset, method=method, planned=planned[dataset], completed=n,
                     TP=tp, FP=fp, FN=fn,
                     mean_case_F1=sum(f1s) / n,
                     pooled_F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                     status='complete' if n == planned[dataset] else 'incomplete')
        if dataset == 'plethodon':
            per_pair = defaultdict(list)
            for r in rs:
                pid = pair_of.get(r['case'])
                if pid is None:
                    raise ValueError(f'plethodon row without a pair id: {r["case"]}')
                per_pair[pid].append(r['F1'])
            entry['pair_equal_F1'] = sum(sum(v) / len(v) for v in per_pair.values()) / len(per_pair)
            entry['pairs'] = len(per_pair)
        table.append(entry)
    return table


def compare_with_reference(table, reference: Path):
    """Compare against a reference table: integer counts exact, values to 1e-12."""
    ref = {(r['dataset'], r['method'].replace('_', '-')): r
           for r in csv.DictReader(Path(reference).open())}
    checked, problems = [], []
    for row in table:
        key = (row['dataset'], row['method'].replace('_', '-'))
        r = ref.get(key)
        if r is None:
            problems.append(dict(dataset=key[0], method=key[1], issue='no reference row'))
            continue
        if not r.get('TP'):
            continue                    # not reported in the reference; nothing to compare
        seen = {}
        for field, mine in (('TP', row['TP']), ('FP', row['FP']), ('FN', row['FN'])):
            theirs = int(r[field])
            seen[field] = dict(mine=mine, reference=theirs, ok=mine == theirs)
            if mine != theirs:
                problems.append(dict(dataset=key[0], method=key[1], issue=f'{field} differs', mine=mine, reference=theirs))
        for field, mine in (('mean_case_F1', row['mean_case_F1']), ('pooled_F1', row['pooled_F1']),
                            ('specimen_pair_equal_F1', row.get('pair_equal_F1'))):
            if mine is None or not r.get(field):
                continue
            theirs = float(r[field])
            ok = abs(mine - theirs) <= TOL
            seen[field] = dict(mine=mine, reference=theirs, ok=ok)
            if not ok:
                problems.append(dict(dataset=key[0], method=key[1], issue=f'{field} differs', mine=mine, reference=theirs))
        checked.append(dict(dataset=key[0], method=key[1], fields=seen,
                            ok=all(v['ok'] for v in seen.values())))
    return dict(tolerance=TOL, checked=checked, problems=problems,
                ok=not problems and bool(checked))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--points', type=Path, required=True)
    ap.add_argument('--rows', type=Path, required=True, help='directory holding the per-case rows')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path)
    args = ap.parse_args()
    rows, sources = load_rows(args.rows)
    table = aggregate(rows, args.points)
    report = dict(schema='point-table/1', rows=len(rows), sources=sources, table=table)
    if args.reference:
        report['reference_check'] = compare_with_reference(table, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    for row in table:
        pair = f" pair_equal_F1={row['pair_equal_F1']:.9f}" if 'pair_equal_F1' in row else ''
        print(f"{row['dataset']:11s} {row['method']:16s} n={row['completed']:3d}/{row['planned']:3d} "
              f"TP={row['TP']:5d} FP={row['FP']:4d} FN={row['FN']:4d} "
              f"mean={row['mean_case_F1']:.9f} pooled={row['pooled_F1']:.9f}{pair} [{row['status']}]")
    if args.reference:
        check = report['reference_check']
        print(f"reference: {len(check['checked'])} rows checked, {len(check['problems'])} problem(s)")
        for p in check['problems']:
            print('  ', p)
        return 0 if check['ok'] else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
