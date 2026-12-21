"""Tests for the point_benchmark pipeline helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from point_benchmark.point_inputs import array_sha, load_point_input, load_score_map
from point_benchmark.point_inputs_build import payload_hashes, sha_bytes, unit_shape, rotate_points
from point_benchmark.point_score import counts
from point_benchmark.util import atomic_json, read, sha


def _write_case(root: Path, case_id: str, source: np.ndarray, target: np.ndarray, gt):
    inp = root / 'point_inputs' / f'{case_id}.npz'
    sm = root / 'score_maps' / f'{case_id}.json'
    inp.parent.mkdir(parents=True, exist_ok=True)
    sm.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(identity=dict(case_id=case_id, dataset='toy', purpose='test'),
                payload=payload_hashes(source, target))
    np.savez_compressed(inp, _meta=np.asarray(json.dumps(meta, sort_keys=True)),
                        source=source, target=target)
    truth = dict(GT=gt, n_source=int(len(source)), n_target=int(len(target)))
    sm.write_text(json.dumps(truth) + '\n')
    return inp, sm


def test_load_point_input_verifies_digests(tmp_path):
    src = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    tgt = src + 0.5
    inp, sm = _write_case(tmp_path, 'case_a', src, tgt, [[0, 0], [1, 1]])
    case = dict(case_id='case_a', dataset='toy', purpose='test',
                input='point_inputs/case_a.npz', input_sha256=sha(inp),
                score_map='score_maps/case_a.json', score_map_sha256=sha(sm),
                n_source=2, n_target=2)
    arrays = load_point_input(tmp_path, case)
    assert np.array_equal(arrays['source'], src)
    assert np.array_equal(arrays['target'], tgt)
    truth = load_score_map(tmp_path, case)
    assert truth['GT'] == [[0, 0], [1, 1]]

    # A tampered array fails even when the file digest is refreshed.
    with np.load(inp, allow_pickle=False) as z:
        meta = json.loads(str(z['_meta'].item()))
        bad = np.array(z['target'], copy=True)
        bad[0, 0] += 1.0
        np.savez_compressed(inp, _meta=np.asarray(json.dumps(meta, sort_keys=True)),
                            source=z['source'], target=bad)
    case['input_sha256'] = sha(inp)
    with pytest.raises(ValueError, match='digest'):
        load_point_input(tmp_path, case)


def test_payload_hash_uses_reader_convention():
    a = np.arange(6, dtype=np.float64).reshape(3, 2)
    assert payload_hashes(a, a)['source'] == array_sha(a)


def test_counts_perfect_and_partial():
    gt = [[0, 0], [1, 1], [2, 2]]
    assert counts(gt, [[0, 0], [1, 1], [2, 2]], 3, 3) == dict(TP=3, FP=0, FN=0, F1=1.0)
    got = counts(gt, [[0, 0], [1, 2]], 3, 3)
    assert got['TP'] == 1 and got['FP'] == 1 and got['FN'] == 2
    assert got['F1'] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    with pytest.raises(ValueError, match='one-to-one'):
        counts(gt, [[0, 0], [0, 1]], 3, 3)
    with pytest.raises(ValueError, match='Duplicate/invalid'):
        counts(gt, [[0, 0], [0, 0]], 3, 3)
    with pytest.raises(ValueError, match='Duplicate/invalid'):
        counts(gt, [[3, 0]], 3, 3)


def test_unit_shape_and_rotate_points():
    pts = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    shaped = unit_shape(pts)
    assert np.allclose(shaped.mean(axis=0), 0.0)
    assert np.isclose(np.sqrt((shaped ** 2).sum(axis=1).mean()), 1.0)
    rot = rotate_points(pts, 90.0)
    center = pts.mean(axis=0)
    assert np.isclose(np.linalg.norm(rot - center, axis=1).max(),
                      np.linalg.norm(pts - center, axis=1).max())


def test_atomic_json_roundtrip(tmp_path):
    path = tmp_path / 'sub' / 'record.json'
    atomic_json(path, {'a': 1, 'b': [1, 2]})
    assert read(path) == {'a': 1, 'b': [1, 2]}
    assert sha_bytes(b'abc') == sha_bytes(b'abc')


@pytest.mark.parametrize('label,tp,mean,issue', [
    ('sfb-sharedH', 2, 1, None),
    ('other', 2, 1, 'no reference row'),
    ('sfb_sharedH', 1, 1, 'TP differs'),
    ('sfb_sharedH', 2, .5, 'mean_case_F1 differs'),
])
def test_sfb_reference_comparison(tmp_path, label, tp, mean, issue):
    from point_benchmark.point_table import compare_with_reference

    reference = tmp_path / 'reference.csv'
    reference.write_text('dataset,method,TP,FP,FN,mean_case_F1,pooled_F1\n'
                         f'toy,{label},{tp},0,0,{mean},1\n')
    row = dict(dataset='toy', method='sfb_sharedH', TP=2, FP=0, FN=0,
               mean_case_F1=1., pooled_F1=1.)
    report = compare_with_reference([row], reference)
    assert report['ok'] == (issue is None)
    assert [p['issue'] for p in report['problems']] == ([] if issue is None else [issue])
    for problem in report['problems']:
        assert (problem['dataset'], problem['method']) == ('toy', 'sfb-sharedH')
