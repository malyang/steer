"""Tie tolerance must reach all three SteerFB heads (+H, +ICM, +GC)."""
from __future__ import annotations

import numpy as np
import pytest

from src import graph_cut_matching as G
from src import methods as M


def _points(n=12, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.uniform(0, 100, size=(n, 2))
    tgt = src + rng.normal(0, 0.5, size=(n, 2))
    return src, tgt


def test_the_config_has_the_field_and_it_defaults_to_zero():
    assert G.GraphCutConfig().assignment_tie_atol == 0.0
    assert G.GraphCutConfig(assignment_tie_atol=1e-9).assignment_tie_atol == 1e-9


def test_a_negative_tolerance_is_refused():
    from src.steerable_assignment import SteerableAssignmentConfig
    with pytest.raises(ValueError):
        G.GraphCutConfig(assignment_tie_atol=-1e-9).validate()
    with pytest.raises(ValueError):
        SteerableAssignmentConfig(assignment_tie_atol=-1e-9).validate()
    assert SteerableAssignmentConfig().assignment_tie_atol == 0.0


@pytest.mark.parametrize("head", ["steerfb_h", "steerfb_icm", "steerfb_gc"])
def test_every_head_accepts_tolerance_in_both_places(head):
    src, tgt = _points()
    cfg = {"assignment_tie_atol": 1e-9, "allow_unmatched": False}
    res = getattr(M, head)(src, tgt, matcher_config=dict(cfg),
                           graph_config=dict(cfg, backend="dinic"))
    assert len(res.matches) == len(src)


@pytest.mark.parametrize("tol", [0.0, 1e-9])
def test_the_final_projection_receives_the_tolerance(monkeypatch, tol):
    seen = []
    real = G.shared_assign

    def spy(cost, policy, **kw):
        seen.append(kw.get("tie_tolerance", "MISSING"))
        return real(cost, policy, **kw)

    monkeypatch.setattr(G, "shared_assign", spy)
    src, tgt = _points()
    cost = np.linalg.norm(src[:, None, :] - tgt[None, :, :], axis=-1)
    G.match_displacement_mrf(cost, src, tgt, optimizer="icm",
                             config=G.GraphCutConfig(backend="dinic", assignment_tie_atol=tol))
    assert seen and seen[-1] == tol, seen


def test_zero_default_is_bit_identical_to_explicit_zero():
    src, tgt = _points(seed=3)
    cost = np.linalg.norm(src[:, None, :] - tgt[None, :, :], axis=-1)
    a = G.match_displacement_mrf(cost, src, tgt, optimizer="icm",
                                 config=G.GraphCutConfig(backend="dinic"))
    b = G.match_displacement_mrf(cost, src, tgt, optimizer="icm",
                                 config=G.GraphCutConfig(backend="dinic", assignment_tie_atol=0.0))
    assert [tuple(m) for m in a.matches] == [tuple(m) for m in b.matches]


@pytest.mark.parametrize("tol", [0.0, 1e-9])
def test_the_angle_search_assignment_receives_the_tolerance(monkeypatch, tol):
    from src import steerable_assignment as S
    seen = []
    real = S.shared_assign

    def spy(cost, policy, **kw):
        seen.append(kw.get("tie_tolerance", "MISSING"))
        return real(cost, policy, **kw)

    monkeypatch.setattr(S, "shared_assign", spy)
    src, tgt = _points(seed=5)
    M.steerfb_h(src, tgt, matcher_config={"assignment_tie_atol": tol})
    assert seen and set(seen) == {tol}, seen


def test_the_comparison_counts_real_flips():
    from src.partial_assignment import RejectionPolicy, assign, compare_with_v1
    cost = np.array([[2e-10, 0.0], [0.0, 2e-10]])        # original takes the anti-diagonal
    v1 = assign(cost, RejectionPolicy(), 0.0)
    v2 = assign(cost, RejectionPolicy(), 1e-9)            # quantised to all zeros
    assert set(v1.matches) != set(v2.matches)
    got = compare_with_v1(cost, RejectionPolicy(), v2, 1e-9)
    assert got["v2_vs_v1_compared"] is True and got["v2_vs_v1_changed_pairs"] == 2
    assert got["v2_vs_v1_dropped_pairs"] == 2
    same = compare_with_v1(np.eye(3), RejectionPolicy(), assign(np.eye(3), RejectionPolicy(), 1e-9), 1e-9)
    assert same["v2_vs_v1_changed_pairs"] == 0
    assert compare_with_v1(cost, RejectionPolicy(), v1, 0.0) == {"v2_vs_v1_compared": False}


def test_the_comparison_sees_a_v2_only_drop():
    from src.partial_assignment import AssignmentResult, RejectionPolicy, compare_with_v1
    cost = np.array([[0.0, 5.0], [5.0, 0.0]])
    fewer = AssignmentResult(matches=[(0, 0)], unmatched_source=[1], unmatched_target=[1],
                             objective=0.0, n_source=2, n_target=2)
    got = compare_with_v1(cost, RejectionPolicy(), fewer, 1e-9)
    assert got["v2_vs_v1_changed_pairs"] == 0 and got["v2_vs_v1_dropped_pairs"] == 1


@pytest.mark.parametrize("head,key", [("steerfb_h", None), ("steerfb_icm", "final_projection_v2_vs_v1"),
                                      ("steerfb_gc", "final_projection_v2_vs_v1")])
@pytest.mark.parametrize("tol", [0.0, 1e-9])
def test_every_head_records_the_comparison(head, key, tol):
    src, tgt = _points(seed=7)
    cfg = {"assignment_tie_atol": tol, "allow_unmatched": False}
    res = getattr(M, head)(src, tgt, matcher_config=dict(cfg), graph_config=dict(cfg, backend="dinic"))
    d = res.diagnostics["final_projection"] if key is None else res.diagnostics[key]
    assert d["v2_vs_v1_compared"] is (tol > 0)
    if tol > 0:
        assert isinstance(d["v2_vs_v1_changed_pairs"], int)
