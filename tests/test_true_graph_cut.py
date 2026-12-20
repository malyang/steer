"""Tests for the displacement-label MRF graph-cut / ICM solver and partial assignment."""
from __future__ import annotations

import importlib.util
import itertools

import numpy as np
import pytest

from src.graph_cut_matching import (
    GraphCutConfig,
    match_displacement_mrf,
    mrf_energy,
    optimize_alpha_expansion,
    prepare_displacement_mrf,
    solve_binary_submodular,
)
from src.matching import match_partial_hungarian
from src.methods import POINT_METHODS, get_method


def _explicit_binary(bits, unary0, unary1, pairwise):
    value = 0.0
    for i, bit in enumerate(bits):
        value += unary1[i] if bit else unary0[i]
    for i, j, e00, e01, e10, e11 in pairwise:
        value += ((e00, e01), (e10, e11))[bits[i]][bits[j]]
    return float(value)


def test_binary_graph_cut_matches_bruteforce():
    unary0 = np.array([0.2, -0.1, 0.7])
    unary1 = np.array([0.4, 0.6, -0.2])
    pairwise = [
        (0, 1, 0.1, 0.8, 0.7, 0.2),  # margin = 1.2
        (1, 2, 0.3, 0.9, 1.0, 0.4),  # margin = 1.2
    ]
    labels, energy, info = solve_binary_submodular(
        unary0, unary1, pairwise, backend="networkx"
    )
    brute = min(
        _explicit_binary(bits, unary0, unary1, pairwise)
        for bits in itertools.product([0, 1], repeat=3)
    )
    assert np.isclose(energy, brute)
    assert np.isclose(
        _explicit_binary(tuple(labels.tolist()), unary0, unary1, pairwise), brute
    )
    assert info["backend"] == "dinic"


def test_binary_graph_cut_randomized_against_exhaustive_search():
    rng = np.random.default_rng(20260806)
    for n in range(2, 7):
        for _ in range(40):
            unary0 = rng.normal(size=n)
            unary1 = rng.normal(size=n)
            pairwise = []
            for i in range(n - 1):
                e00, e01, e10 = rng.uniform(-0.2, 1.0, size=3)
                # Construct a valid submodular E11 with nontrivial slack.
                e11 = e01 + e10 - e00 - rng.uniform(0.0, 1.0)
                pairwise.append((i, i + 1, e00, e01, e10, e11))
            labels, energy, _ = solve_binary_submodular(
                unary0, unary1, pairwise, backend="dinic"
            )
            brute = min(
                _explicit_binary(bits, unary0, unary1, pairwise)
                for bits in itertools.product([0, 1], repeat=n)
            )
            explicit = _explicit_binary(
                tuple(labels.tolist()), unary0, unary1, pairwise
            )
            assert np.isclose(energy, brute, atol=1e-8)
            assert np.isclose(explicit, brute, atol=1e-8)


@pytest.mark.skipif(
    importlib.util.find_spec("maxflow") is None,
    reason="PyMaxflow (optional backend) is not installed",
)
def test_pymaxflow_backend_matches_exhaustive_search():
    unary0 = np.array([0.3, -0.1, 0.6, 0.2])
    unary1 = np.array([0.0, 0.7, -0.2, 0.5])
    pairwise = [
        (0, 1, 0.0, 0.7, 0.4, 0.1),
        (1, 2, 0.2, 0.8, 0.9, 0.3),
        (2, 3, 0.1, 0.6, 0.5, 0.0),
    ]
    labels, energy, info = solve_binary_submodular(
        unary0, unary1, pairwise, backend="pymaxflow"
    )
    brute = min(
        _explicit_binary(bits, unary0, unary1, pairwise)
        for bits in itertools.product([0, 1], repeat=4)
    )
    assert np.isclose(energy, brute, atol=1e-8)
    assert np.isclose(
        _explicit_binary(tuple(labels.tolist()), unary0, unary1, pairwise),
        brute,
        atol=1e-8,
    )
    assert info["backend"] == "pymaxflow"


def test_non_submodular_move_fails_closed():
    # E00 + E11 = 2 > 0 = E01 + E10.
    with pytest.raises(ValueError, match="non-submodular"):
        solve_binary_submodular(
            np.zeros(2),
            np.zeros(2),
            [(0, 1, 1.0, 0.0, 0.0, 1.0)],
            backend="networkx",
        )


def test_alpha_expansion_decreases_explicit_metric_energy():
    unary = np.array(
        [
            [0.0, 0.8, 1.2],
            [0.7, 0.1, 0.8],
            [1.0, 0.7, 0.0],
        ]
    )
    metric = np.abs(np.arange(3)[:, None] - np.arange(3)[None, :]).astype(float)
    edges = [(0, 1, 1.0), (1, 2, 1.0)]
    initial = np.array([0, 0, 0])
    before = mrf_energy(initial, unary, edges, metric, 0.5)
    labels, info = optimize_alpha_expansion(
        unary,
        edges,
        metric,
        lambda_smooth=0.5,
        max_cycles=5,
        backend="networkx",
        max_networkx_nodes=32,
        submodularity_tol=1e-9,
        acceptance_tol=1e-12,
        initial_labels=initial,
    )
    after = mrf_energy(labels, unary, edges, metric, 0.5)
    assert after <= before + 1e-12
    assert np.isclose(after, info["final_energy"])
    assert info["moves"] >= 3
    assert info["min_submodularity_margin"] >= -1e-12


def _translated_case(n=6):
    source = np.column_stack([np.arange(n, dtype=float), np.arange(n, dtype=float) ** 2 / n])
    target = source + np.array([4.0, -2.0])
    cost = np.ones((n, n), dtype=float)
    np.fill_diagonal(cost, 0.0)
    return source, target, cost


def test_ps_icm_and_ps_gc_can_share_exact_same_mrf():
    source, target, cost = _translated_case()
    cfg = GraphCutConfig(
        candidate_k=3,
        max_labels=12,
        k_neighbors=2,
        backend="networkx",
        max_networkx_nodes=64,
        lambda_smooth=0.2,
    )
    prepared = prepare_displacement_mrf(cost, source, target, cfg)
    assert prepared["unary"].shape[0] == len(source)
    assert np.allclose(prepared["label_metric"], prepared["label_metric"].T)
    assert np.allclose(np.diag(prepared["label_metric"]), 0.0)

    icm = match_displacement_mrf(cost, source, target, optimizer="icm", config=cfg)
    gc = match_displacement_mrf(cost, source, target, optimizer="graph_cut", config=cfg)
    expected = [(i, i) for i in range(len(source))]
    assert icm.matches == expected
    assert gc.matches == expected
    assert gc.backend == "dinic"
    assert gc.final_energy <= gc.initial_energy + 1e-10
    assert icm.final_energy <= icm.initial_energy + 1e-10
    assert gc.diagnostics["global_optimum_claim"] is False
    assert gc.diagnostics["final_one_to_one"] is True
    assert 0.0 <= gc.diagnostics["raw_collision_rate"] <= 1.0
    assert len(gc.diagnostics["raw_target_choice"]) == len(source)


def test_partial_projection_preserves_one_to_one_and_unmatched():
    source = np.array([[0.0, 0.0], [1.0, 0.0], [20.0, 20.0]])
    target = np.array([[3.0, 1.0], [4.0, 1.0]])
    cost = np.array([[0.0, 1.0], [1.0, 0.0], [4.0, 4.0]])
    cfg = GraphCutConfig(
        candidate_k=2,
        max_labels=8,
        k_neighbors=1,
        backend="networkx",
        max_networkx_nodes=32,
        allow_unmatched=True,
        unmatched_source_cost=0.8,
        unmatched_target_cost=0.8,
    )
    result = match_displacement_mrf(cost, source, target, optimizer="graph_cut", config=cfg)
    assert len({i for i, _ in result.matches}) == len(result.matches)
    assert len({j for _, j in result.matches}) == len(result.matches)
    assert 2 in result.unmatched_source


def test_partial_hungarian_uses_explicit_private_dummies():
    cost = np.array(
        [
            [0.05, 0.80],
            [0.90, 0.10],
            [4.00, 4.00],
        ],
        dtype=float,
    )
    matches, unmatched_s, unmatched_t, objective = match_partial_hungarian(
        cost,
        unmatched_source_cost=0.5,
        unmatched_target_cost=0.5,
        return_unmatched=True,
    )
    assert matches == [(0, 0), (1, 1)]
    assert unmatched_s == [2]
    assert unmatched_t == []
    assert np.isclose(objective, 0.05 + 0.10 + 0.50)


def test_graph_cut_is_deterministic_for_fixed_inputs():
    source, target, cost = _translated_case(n=8)
    cfg = GraphCutConfig(
        candidate_k=4,
        max_labels=16,
        k_neighbors=3,
        backend="dinic",
        max_networkx_nodes=64,
        lambda_smooth=0.3,
    )
    first = match_displacement_mrf(
        cost, source, target, optimizer="graph_cut", config=cfg
    )
    second = match_displacement_mrf(
        cost, source, target, optimizer="graph_cut", config=cfg
    )
    assert first.matches == second.matches
    assert first.labels == second.labels
    assert np.isclose(first.final_energy, second.final_energy)
    assert first.diagnostics["optimizer_trace"] == second.diagnostics["optimizer_trace"]


def test_method_registry_and_get_method():
    required = {
        "PS+H",
        "PS+H-0710",
        "PS+H-shared",
        "PS+ICM",
        "Legacy PS+GC",
        "PS+GC",
        "SC+H",
        "SC+ICM",
        "SC+GC",
        "SteerFB+H",
        "SteerFB+ICM",
        "SteerFB+GC",
        "Coord+H",
        "ZM+H",
        "ICP+H",
        "CPD-rigid+H",
        "CPD-nonrigid+H",
    }
    assert required == set(POINT_METHODS)
    assert get_method("Coord+H")(np.array([[0.0, 0.0], [1.0, 0.0]]),
                                np.array([[0.0, 0.0], [1.0, 0.0]])) == [(0, 0), (1, 1)]
    with pytest.raises(KeyError, match="Ambiguous method name"):
        get_method("SteerFB")
    with pytest.raises(KeyError, match="unknown method"):
        get_method("not-a-method")


def test_networkx_partition_matches_reported_cut_with_zero_antiparallel_arcs():
    unary0 = np.array([0.0, 0.0, 0.2, 0.0])
    unary1 = np.array([0.0, 0.1, 0.0, 0.0])
    pairwise = [
        (0, 1, 0.0, 0.3, 0.3, 0.0),
        (1, 2, 0.1, 0.4, 0.2, 0.0),
        (2, 3, 0.0, 0.25, 0.25, 0.0),
        (0, 3, 0.2, 0.2, 0.2, 0.0),
    ]
    labels, energy, _ = solve_binary_submodular(
        unary0, unary1, pairwise, backend="networkx"
    )
    explicit = _explicit_binary(tuple(labels.tolist()), unary0, unary1, pairwise)
    brute = min(
        _explicit_binary(bits, unary0, unary1, pairwise)
        for bits in itertools.product([0, 1], repeat=4)
    )
    assert np.isclose(explicit, energy)
    assert np.isclose(energy, brute)
