"""True graph-cut optimisation for feature-guided 2-D point correspondence.

This module deliberately separates three objects that were conflated in the
earlier code base:

* a feature extractor (SC, Fourier--Bessel power spectrum, steerable complex
  Fourier--Bessel coefficients, ...),
* a *joint* displacement-label Markov random field (MRF), and
* an optimiser for that same MRF (deterministic ICM or alpha-expansion moves
  solved by s--t minimum cut).

The earlier function named ``match_graph_cut`` was a random-order directed
local update and did not construct a flow network.  It is retained elsewhere
only as a legacy comparator.  The implementation below performs genuine
max-flow/min-cut moves and checks graph representability instead of silently
clipping non-submodular terms.

Why displacement labels rather than target-index labels?
---------------------------------------------------------
A direct target-index MRF with the desirable distance-preservation potential

    | ||x_i-x_k|| - ||y_j-y_l|| |

is generally *not* metric/submodular under alpha-expansion, and a global
one-to-one (all-different) constraint is not representable by ordinary pairwise
s--t cuts.  Calling an optimiser "graph cut" for that objective would therefore
be mathematically misleading.

We instead infer a smooth field of displacement prototypes.  The label metric
is a truncated Euclidean distance between prototypes, hence a proper metric.
Every alpha-expansion binary move is submodular and is solved exactly by a
minimum cut. ``output_policy='mrf_target_choice'`` returns the target candidate
selected by each source's inferred label, allowing shared targets. The default
``'hungarian'`` retains the final one-to-one projection. The MRF move
is exact; neither complete pipeline claims globally optimal quadratic assignment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .partial_assignment import RejectionPolicy
from .partial_assignment import assign as shared_assign
from .partial_assignment import compare_with_v1
from scipy.spatial.distance import cdist

try:  # production backend
    import maxflow  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    maxflow = None

Match = Tuple[int, int]
Edge = Tuple[int, int, float]


@dataclass
class _FlowEdge:
    to: int
    rev: int
    capacity: float


class _Dinic:
    """Small deterministic floating-point Dinic implementation.

    PyMaxflow is the recommended production backend.  This implementation is a
    dependency-free correctness backend for tests and small cases; unlike a
    NetworkX-based route it derives labels directly from the final
    residual graph and verifies the cut capacity.
    """

    def __init__(self, n_nodes: int, eps: float = 1e-12) -> None:
        self.graph: List[List[_FlowEdge]] = [[] for _ in range(n_nodes)]
        self.eps = float(eps)

    def add_edge(self, u: int, v: int, capacity: float) -> None:
        cap = float(capacity)
        if not np.isfinite(cap) or cap < -self.eps:
            raise ValueError(f"invalid flow capacity {cap}")
        cap = max(0.0, cap)
        forward = _FlowEdge(v, len(self.graph[v]), cap)
        reverse = _FlowEdge(u, len(self.graph[u]), 0.0)
        self.graph[u].append(forward)
        self.graph[v].append(reverse)

    def max_flow(self, source: int, sink: int) -> float:
        total = 0.0
        n = len(self.graph)
        while True:
            level = [-1] * n
            level[source] = 0
            queue = [source]
            for u in queue:
                for edge in self.graph[u]:
                    if edge.capacity > self.eps and level[edge.to] < 0:
                        level[edge.to] = level[u] + 1
                        queue.append(edge.to)
            if level[sink] < 0:
                break
            it = [0] * n

            def send(u: int, pushed: float) -> float:
                if u == sink:
                    return pushed
                while it[u] < len(self.graph[u]):
                    edge = self.graph[u][it[u]]
                    if edge.capacity > self.eps and level[edge.to] == level[u] + 1:
                        value = send(edge.to, min(pushed, edge.capacity))
                        if value > self.eps:
                            edge.capacity -= value
                            self.graph[edge.to][edge.rev].capacity += value
                            return value
                    it[u] += 1
                return 0.0

            while True:
                pushed = send(source, float("inf"))
                if pushed <= self.eps:
                    break
                total += pushed
        return float(total)

    def source_reachable(self, source: int) -> np.ndarray:
        seen = np.zeros(len(self.graph), dtype=bool)
        seen[source] = True
        queue = [source]
        for u in queue:
            for edge in self.graph[u]:
                if edge.capacity > self.eps and not seen[edge.to]:
                    seen[edge.to] = True
                    queue.append(edge.to)
        return seen


@dataclass(frozen=True)
class GraphCutConfig:
    """Configuration shared by the ICM and alpha-expansion variants."""

    candidate_k: int = 8
    max_labels: int = 48
    k_neighbors: int = 6
    lambda_smooth: float = 0.35
    displacement_weight: float = 0.35
    displacement_truncation: float = 1.0
    feature_normalization: str = "p95"  # p95 | median | max | none
    # The caller has already normalised the unary with the shared scale s_d
    # (shared tau protocol). When True, feature_normalization must be "none";
    # otherwise ICM/GC would silently normalise a second time while +H would
    # not.
    unary_pre_normalized: bool = False
    max_cycles: int = 8
    backend: str = "auto"  # auto | pymaxflow | dinic (networkx is a legacy alias)
    max_networkx_nodes: int = 256  # retained name for config compatibility
    allow_unmatched: bool = False
    unmatched_source_cost: float = 1.0
    unmatched_target_cost: float = 1.0
    # Assignment tie tolerance for the final projection. 0.0 preserves the
    # original behaviour bit for bit. Must equal
    # matcher_config.assignment_tie_atol (checked by
    # methods.assert_steerfb_policy_coherent).
    assignment_tie_atol: float = 0.0
    include_zero_label: bool = True
    acceptance_tol: float = 1e-10
    submodularity_tol: float = 1e-9
    eps: float = 1e-12
    # Explicit opt-in for task-scoped direct comparisons. The default keeps
    # the Hungarian/partial-Hungarian output.
    output_policy: str = "hungarian"  # hungarian | mrf_target_choice

    def validate(self) -> None:
        if self.output_policy not in {"hungarian", "mrf_target_choice"}:
            raise ValueError("unknown MRF output_policy")
        if self.output_policy == "mrf_target_choice" and self.allow_unmatched:
            raise ValueError("mrf_target_choice has no rejection rule; allow_unmatched must be false")
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        if self.max_labels < 1:
            raise ValueError("max_labels must be positive")
        if self.k_neighbors < 1:
            raise ValueError("k_neighbors must be positive")
        if self.lambda_smooth < 0 or self.displacement_weight < 0:
            raise ValueError("energy weights must be non-negative")
        if self.displacement_truncation <= 0:
            raise ValueError("displacement_truncation must be positive")
        if not self.assignment_tie_atol >= 0.0:
            raise ValueError("assignment_tie_atol must be non-negative")
        if self.feature_normalization not in {"p95", "median", "max", "none"}:
            raise ValueError("unknown feature_normalization")
        if self.unary_pre_normalized and self.feature_normalization != "none":
            raise ValueError(
                "unary_pre_normalized=True requires feature_normalization='none'; "
                f"got {self.feature_normalization!r}. Under the shared tau protocol "
                "the unary has already been normalised by the shared scale s_d; "
                "normalising again inside the MRF would make ICM/GC normalise twice "
                "while +H normalises once (double normalisation).")
        if self.max_cycles < 1:
            raise ValueError("max_cycles must be positive")
        if self.backend not in {"auto", "pymaxflow", "dinic", "networkx"}:
            raise ValueError("backend must be auto, pymaxflow, or dinic")
        if self.max_networkx_nodes < 1:
            raise ValueError("max_networkx_nodes must be positive")
        if self.unmatched_source_cost < 0 or self.unmatched_target_cost < 0:
            raise ValueError("unmatched costs must be non-negative")
        if self.acceptance_tol < 0 or self.submodularity_tol < 0:
            raise ValueError("tolerances must be non-negative")


@dataclass
class GraphCutResult:
    """Auditable output from graph-cut/ICM displacement regularisation."""

    matches: List[Match]
    unmatched_source: List[int]
    unmatched_target: List[int]
    optimizer: str
    backend: str
    initial_energy: float
    final_energy: float
    labels: List[int]
    prototypes: List[List[float]]
    n_edges: int
    n_expansion_moves: int = 0
    n_accepted_moves: int = 0
    n_cycles: int = 0
    min_submodularity_margin: Optional[float] = None
    assignment_objective: Optional[float] = None
    diagnostics: Dict[str, object] = field(default_factory=dict)
    def __getstate__(self):
        """Drop ``final_cost`` when pickling.

        Making it a plain attribute rather than a dataclass field keeps it out
        of ``dataclasses.asdict`` and ``repr``, but pickle serialises the whole
        instance ``__dict__`` by default, so a dynamically attached N x M array
        would still be copied (for 40 x 40: 15,845 B vs 2,905 B). It is an
        in-process transient: callers use it once and it should not be
        transferred across processes.
        """
        state = dict(self.__dict__)
        state.pop("final_cost", None)
        return state

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema_version": ("true-graph-cut-correspondence/1.1"
                               if self.diagnostics.get("output_policy") == "mrf_target_choice"
                               else "true-graph-cut-correspondence/1.0"),
            "output_policy": self.diagnostics.get("output_policy", "hungarian"),
            "matches": [[int(i), int(j)] for i, j in self.matches],
            "unmatched_source": [int(i) for i in self.unmatched_source],
            "unmatched_target": [int(j) for j in self.unmatched_target],
            "optimizer": self.optimizer,
            "backend": self.backend,
            "initial_energy": float(self.initial_energy),
            "final_energy": float(self.final_energy),
            "labels": [int(v) for v in self.labels],
            "prototypes": [[float(a), float(b)] for a, b in self.prototypes],
            "n_edges": int(self.n_edges),
            "n_expansion_moves": int(self.n_expansion_moves),
            "n_accepted_moves": int(self.n_accepted_moves),
            "n_cycles": int(self.n_cycles),
            "min_submodularity_margin": (
                None if self.min_submodularity_margin is None
                else float(self.min_submodularity_margin)
            ),
            "assignment_objective": (
                None if self.assignment_objective is None
                else float(self.assignment_objective)
            ),
            "config": self.diagnostics.get("config"),
            "diagnostics": self.diagnostics,
        }


def _as_points(x, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        raise ValueError(f"{name} must be a non-empty (N,2) array; got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _as_cost(x, n_source: int, n_target: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (n_source, n_target):
        raise ValueError(
            f"feature_cost must have shape {(n_source, n_target)}; got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("feature_cost contains NaN or Inf")
    if np.any(arr < -1e-12):
        raise ValueError("feature_cost must be non-negative")
    return np.maximum(arr, 0.0)


def _normalize_cost(cost: np.ndarray, mode: str, eps: float) -> Tuple[np.ndarray, float]:
    if mode == "none":
        return cost.copy(), 1.0
    positive = cost[cost > eps]
    if positive.size == 0:
        return np.zeros_like(cost), 1.0
    if mode == "max":
        scale = float(np.max(positive))
    elif mode == "median":
        scale = float(np.median(positive))
    elif mode == "p95":
        scale = float(np.percentile(positive, 95))
    else:  # validated earlier
        raise ValueError(mode)
    if not np.isfinite(scale) or scale <= eps:
        scale = 1.0
    return cost / scale, scale


def _stable_topk(cost: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), cost.shape[1])
    # Stable sorting makes ties independent of quicksort implementation details.
    return np.argsort(cost, axis=1, kind="mergesort")[:, :k]


def _candidate_displacements(
    source: np.ndarray,
    target: np.ndarray,
    feature_cost: np.ndarray,
    candidate_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = _stable_topk(feature_cost, candidate_k)
    rows = np.arange(len(source))[:, None]
    disp = target[indices] - source[:, None, :]
    scores = feature_cost[rows, indices]
    return indices, disp, scores


def _farthest_point_prototypes(
    displacements: np.ndarray,
    scores: np.ndarray,
    max_labels: int,
    *,
    include_zero: bool,
    eps: float,
) -> np.ndarray:
    values = np.asarray(displacements, dtype=np.float64).reshape(-1, 2)
    flat_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(values) == 0:
        raise ValueError("no displacement candidates")

    # Lexicographic tie-breaking is explicit and deterministic.
    first_order = np.lexsort((values[:, 1], values[:, 0], flat_scores))
    selected: List[int] = [int(first_order[0])]
    prototypes = [values[selected[0]].copy()]
    if include_zero and np.min(np.linalg.norm(values, axis=1)) > eps:
        prototypes.insert(0, np.zeros(2, dtype=np.float64))

    min_sq = np.sum((values - prototypes[0]) ** 2, axis=1)
    for p in prototypes[1:]:
        min_sq = np.minimum(min_sq, np.sum((values - p) ** 2, axis=1))

    while len(prototypes) < min(max_labels, len(values) + int(include_zero)):
        max_val = float(np.max(min_sq))
        if max_val <= eps * eps:
            break
        candidates = np.flatnonzero(np.isclose(min_sq, max_val, rtol=0.0, atol=eps))
        if len(candidates) > 1:
            local = np.lexsort(
                (values[candidates, 1], values[candidates, 0], flat_scores[candidates])
            )
            idx = int(candidates[int(local[0])])
        else:
            idx = int(candidates[0])
        prototypes.append(values[idx].copy())
        min_sq = np.minimum(min_sq, np.sum((values - values[idx]) ** 2, axis=1))
    return np.asarray(prototypes, dtype=np.float64)


def _robust_displacement_scale(prototypes: np.ndarray, source: np.ndarray, eps: float) -> float:
    if len(prototypes) > 1:
        d = cdist(prototypes, prototypes)
        positive = d[d > eps]
        if positive.size:
            scale = float(np.median(positive))
            if np.isfinite(scale) and scale > eps:
                return scale
    if len(source) > 1:
        d = cdist(source, source)
        positive = d[d > eps]
        if positive.size:
            scale = float(np.median(positive))
            if np.isfinite(scale) and scale > eps:
                return scale
    return 1.0


def _label_metric(prototypes: np.ndarray, scale: float, truncation: float) -> np.ndarray:
    metric = cdist(prototypes, prototypes) / max(scale, 1e-12)
    metric = np.minimum(metric, float(truncation))
    metric = 0.5 * (metric + metric.T)
    np.fill_diagonal(metric, 0.0)
    return metric


def _build_source_graph(source: np.ndarray, k_neighbors: int, eps: float) -> List[Edge]:
    n = len(source)
    if n == 1:
        return []
    k = min(int(k_neighbors), n - 1)
    distances = cdist(source, source)
    edge_map: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        order = np.argsort(distances[i], kind="mergesort")
        # Equal coordinates belong to distinct objects. Stable sorting may put
        # another zero-distance object before i, so remove the actual index.
        neighbors = order[order != i][:k]
        for j in neighbors:
            a, b = (i, int(j)) if i < j else (int(j), i)
            edge_map[(a, b)] = float(distances[a, b])
    positive = np.asarray([d for d in edge_map.values() if d > eps], dtype=np.float64)
    sigma = float(np.median(positive)) if positive.size else 1.0
    sigma = max(sigma, eps)
    edges = []
    for (i, j), d in sorted(edge_map.items()):
        weight = math.exp(-(d * d) / (2.0 * sigma * sigma))
        edges.append((i, j, float(weight)))
    if edges:
        mean_w = float(np.mean([w for _, _, w in edges]))
        if mean_w > eps:
            edges = [(i, j, w / mean_w) for i, j, w in edges]
    return edges


def _build_unary(
    feature_cost: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    candidate_indices: np.ndarray,
    prototypes: np.ndarray,
    displacement_scale: float,
    cfg: GraphCutConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    n, n_labels = len(source), len(prototypes)
    unary = np.empty((n, n_labels), dtype=np.float64)
    target_choice = np.empty((n, n_labels), dtype=np.int64)
    for i in range(n):
        js = candidate_indices[i]
        displacements = target[js] - source[i]
        residual = cdist(displacements, prototypes).T / max(displacement_scale, cfg.eps)
        residual = np.minimum(residual, cfg.displacement_truncation)
        values = feature_cost[i, js][None, :] + cfg.displacement_weight * residual
        arg = np.argmin(values, axis=1)
        unary[i] = values[np.arange(n_labels), arg]
        target_choice[i] = js[arg]
    return unary, target_choice


def mrf_energy(
    labels: np.ndarray,
    unary: np.ndarray,
    edges: Sequence[Edge],
    label_metric: np.ndarray,
    lambda_smooth: float,
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (unary.shape[0],):
        raise ValueError("labels shape mismatch")
    if np.any(labels < 0) or np.any(labels >= unary.shape[1]):
        raise ValueError("labels outside valid range")
    value = float(unary[np.arange(len(labels)), labels].sum())
    for i, j, w in edges:
        value += float(lambda_smooth * w * label_metric[labels[i], labels[j]])
    return float(value)


def _adjacency(n: int, edges: Sequence[Edge]) -> List[List[Tuple[int, float]]]:
    out: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, w in edges:
        out[i].append((j, float(w)))
        out[j].append((i, float(w)))
    return out


def optimize_icm(
    unary: np.ndarray,
    edges: Sequence[Edge],
    label_metric: np.ndarray,
    *,
    lambda_smooth: float,
    max_cycles: int,
    initial_labels: Optional[np.ndarray] = None,
    acceptance_tol: float = 1e-10,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Deterministic coordinate descent on the *same* joint MRF as GC."""
    n, n_labels = unary.shape
    labels = (
        np.argmin(unary, axis=1).astype(np.int64)
        if initial_labels is None
        else np.asarray(initial_labels, dtype=np.int64).copy()
    )
    adjacency = _adjacency(n, edges)
    initial_energy = mrf_energy(labels, unary, edges, label_metric, lambda_smooth)
    energies = [initial_energy]
    cycles = 0
    changed = 0
    accepted_updates = 0
    for cycle in range(max_cycles):
        changed = 0
        for i in range(n):
            local = unary[i].copy()
            for j, w in adjacency[i]:
                local += lambda_smooth * w * label_metric[:, labels[j]]
            best = int(np.argmin(local))
            if local[best] + acceptance_tol < local[labels[i]]:
                labels[i] = best
                changed += 1
                accepted_updates += 1
        cycles = cycle + 1
        energy = mrf_energy(labels, unary, edges, label_metric, lambda_smooth)
        if energy > energies[-1] + max(acceptance_tol, 1e-9):
            raise RuntimeError("ICM increased the explicit joint MRF energy")
        energies.append(energy)
        if changed == 0:
            break
    return labels, {
        "initial_energy": float(initial_energy),
        "final_energy": float(energies[-1]),
        "energies": [float(x) for x in energies],
        "cycles": int(cycles),
        "accepted_updates": int(accepted_updates),
        "stop_reason": "no_improving_update" if changed == 0 else "max_cycles",
    }


def _select_backend(requested: str, n_nodes: int, max_python_nodes: int) -> str:
    if requested == "pymaxflow":
        if maxflow is None:
            raise ImportError("PyMaxflow is required for backend='pymaxflow'")
        return "pymaxflow"
    if requested in {"dinic", "networkx"}:
        if n_nodes > max_python_nodes:
            raise RuntimeError(
                f"the pure-Python Dinic backend is for correctness/smoke runs "
                f"(n={n_nodes} > {max_python_nodes}); install PyMaxflow 1.3.2"
            )
        return "dinic"
    if maxflow is not None:
        return "pymaxflow"
    if n_nodes > max_python_nodes:
        raise RuntimeError(
            f"PyMaxflow is absent and n={n_nodes} exceeds the pure-Python "
            "smoke limit; install PyMaxflow 1.3.2 for large problems"
        )
    return "dinic"


def solve_binary_submodular(
    unary0: np.ndarray,
    unary1: np.ndarray,
    pairwise: Sequence[Tuple[int, int, float, float, float, float]],
    *,
    backend: str = "auto",
    max_networkx_nodes: int = 256,
    submodularity_tol: float = 1e-9,
) -> Tuple[np.ndarray, float, Dict[str, object]]:
    """Solve a binary submodular energy exactly by s--t min-cut.

    ``pairwise`` entries are ``(i, j, E00, E01, E10, E11)``.  A violation of
    ``E00 + E11 <= E01 + E10`` is an error, not something silently truncated.
    """
    unary0 = np.asarray(unary0, dtype=np.float64).copy()
    unary1 = np.asarray(unary1, dtype=np.float64).copy()
    if unary0.shape != unary1.shape or unary0.ndim != 1:
        raise ValueError("binary unaries must be same-length vectors")
    if not np.all(np.isfinite(unary0)) or not np.all(np.isfinite(unary1)):
        raise ValueError("binary unaries contain NaN or Inf")
    n = len(unary0)
    constant = 0.0
    cut_edges: List[Tuple[int, int, float]] = []
    margins: List[float] = []
    for i, j, a, b, c, d in pairwise:
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError("invalid pairwise node index")
        values = np.asarray([a, b, c, d], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("pairwise table contains NaN or Inf")
        margin = float(b + c - a - d)
        margins.append(margin)
        if margin < -submodularity_tol:
            raise ValueError(
                "non-submodular alpha-expansion move: "
                f"E00+E11={a+d:.12g} > E01+E10={b+c:.12g}"
            )
        w = max(0.0, 0.5 * margin)
        constant += float(a)
        unary1[i] += float(c - a - w)
        unary1[j] += float(b - a - w)
        if w > 0:
            cut_edges.append((int(i), int(j), float(w)))

    # Negative unary values are harmless after shifting a per-node constant.
    for i in range(n):
        shift = min(float(unary0[i]), float(unary1[i]))
        constant += shift
        unary0[i] -= shift
        unary1[i] -= shift
        if unary0[i] < -1e-8 or unary1[i] < -1e-8:
            raise RuntimeError("failed to convert binary unary to non-negative capacity")
        unary0[i] = max(0.0, unary0[i])
        unary1[i] = max(0.0, unary1[i])

    chosen_backend = _select_backend(backend, n, max_networkx_nodes)
    if chosen_backend == "pymaxflow":
        graph = maxflow.Graph[float](n, len(cut_edges))
        nodes = graph.add_nodes(n)
        for i in range(n):
            # x=0 -> SOURCE side -> cuts node->sink (unary0)
            # x=1 -> SINK side   -> cuts source->node (unary1)
            graph.add_tedge(nodes[i], float(unary1[i]), float(unary0[i]))
        for i, j, w in cut_edges:
            graph.add_edge(nodes[i], nodes[j], float(w), float(w))
        flow = float(graph.maxflow())
        labels = np.asarray([int(graph.get_segment(nodes[i]) == 1) for i in range(n)])
    else:
        source_node, sink_node = n, n + 1
        graph = _Dinic(n + 2)
        for i in range(n):
            graph.add_edge(source_node, i, float(unary1[i]))
            graph.add_edge(i, sink_node, float(unary0[i]))
        for i, j, w in cut_edges:
            # Two directed arcs encode w * |x_i - x_j|.
            graph.add_edge(i, j, float(w))
            graph.add_edge(j, i, float(w))
        flow = graph.max_flow(source_node, sink_node)
        reachable = graph.source_reachable(source_node)
        labels = np.asarray([int(not reachable[i]) for i in range(n)], dtype=np.int64)

    energy = float(constant + flow)
    return labels, energy, {
        "backend": chosen_backend,
        "constant": float(constant),
        "cut_value": float(flow),
        "n_cut_edges": len(cut_edges),
        "min_submodularity_margin": (
            None if not margins else float(min(margins))
        ),
    }


def optimize_alpha_expansion(
    unary: np.ndarray,
    edges: Sequence[Edge],
    label_metric: np.ndarray,
    *,
    lambda_smooth: float,
    max_cycles: int,
    backend: str,
    max_networkx_nodes: int,
    submodularity_tol: float,
    acceptance_tol: float,
    initial_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Run deterministic alpha-expansion; every binary move is an exact cut."""
    unary = np.asarray(unary, dtype=np.float64)
    n, n_labels = unary.shape
    labels = (
        np.argmin(unary, axis=1).astype(np.int64)
        if initial_labels is None
        else np.asarray(initial_labels, dtype=np.int64).copy()
    )
    if label_metric.shape != (n_labels, n_labels):
        raise ValueError("label_metric shape mismatch")
    current_energy = mrf_energy(labels, unary, edges, label_metric, lambda_smooth)
    initial_energy = current_energy
    energy_trace = [float(current_energy)]
    move_trace: List[Dict[str, object]] = []
    accepted = 0
    moves = 0
    cycles = 0
    min_margin: Optional[float] = None
    used_backend: Optional[str] = None
    improved = False

    for cycle in range(max_cycles):
        improved = False
        for alpha in range(n_labels):
            unary0 = unary[np.arange(n), labels]
            unary1 = unary[:, alpha]
            pairwise = []
            for i, j, w in edges:
                scale = float(lambda_smooth * w)
                li, lj = int(labels[i]), int(labels[j])
                pairwise.append(
                    (
                        i,
                        j,
                        scale * float(label_metric[li, lj]),
                        scale * float(label_metric[li, alpha]),
                        scale * float(label_metric[alpha, lj]),
                        scale * float(label_metric[alpha, alpha]),
                    )
                )
            binary, cut_energy, info = solve_binary_submodular(
                unary0,
                unary1,
                pairwise,
                backend=backend,
                max_networkx_nodes=max_networkx_nodes,
                submodularity_tol=submodularity_tol,
            )
            moves += 1
            used_backend = str(info["backend"])
            margin = info.get("min_submodularity_margin")
            if margin is not None:
                min_margin = float(margin) if min_margin is None else min(min_margin, float(margin))
            candidate = labels.copy()
            candidate[binary == 1] = alpha
            explicit = mrf_energy(candidate, unary, edges, label_metric, lambda_smooth)
            if not np.isclose(explicit, cut_energy, rtol=1e-8, atol=1e-8):
                raise RuntimeError(
                    "min-cut energy does not equal explicit alpha-move energy: "
                    f"cut={cut_energy:.12g}, explicit={explicit:.12g}"
                )
            accept = explicit + acceptance_tol < current_energy
            move_trace.append(
                {
                    "cycle": int(cycle),
                    "alpha": int(alpha),
                    "energy_before": float(current_energy),
                    "energy_after": float(explicit),
                    "accepted": bool(accept),
                    "changed_nodes": int(np.sum(candidate != labels)),
                    "cut_value": float(info["cut_value"]),
                }
            )
            if accept:
                labels = candidate
                current_energy = explicit
                accepted += 1
                improved = True
        cycles = cycle + 1
        energy_trace.append(float(current_energy))
        if not improved:
            break

    return labels, {
        "backend": used_backend or _select_backend(backend, n, max_networkx_nodes),
        "initial_energy": float(initial_energy),
        "final_energy": float(current_energy),
        "energy_trace": energy_trace,
        "moves": int(moves),
        "accepted_moves": int(accepted),
        "cycles": int(cycles),
        "min_submodularity_margin": min_margin,
        "move_trace": move_trace,
        "stop_reason": "no_improving_expansion" if not improved else "max_cycles",
    }


def _augmented_partial(cost: np.ndarray, source_penalty: float, target_penalty: float) -> np.ndarray:
    ns, nt = cost.shape
    finite = cost[np.isfinite(cost)]
    base = float(np.max(finite)) if finite.size else 1.0
    big = max(base, source_penalty, target_penalty, 1.0) * (ns + nt + 10.0)
    aug = np.full((ns + nt, nt + ns), big, dtype=np.float64)
    aug[:ns, :nt] = cost
    aug[ns:, nt:] = 0.0
    for i in range(ns):
        aug[i, nt + i] = source_penalty
    for j in range(nt):
        aug[ns + j, j] = target_penalty
    return aug


def _assignment(
    cost: np.ndarray,
    *,
    allow_unmatched: bool,
    unmatched_source_cost: float,
    unmatched_target_cost: float,
    tie_tolerance: float = 0.0,
) -> Tuple[List[Match], List[int], List[int], float, Dict]:
    """Delegate to the shared decoder ``partial_assignment.assign``.

    All projections must call one common partial-assignment implementation
    with the same tau; two equivalent implementations would drift apart.
    """
    policy = (RejectionPolicy(source_cost=float(unmatched_source_cost),
                              target_cost=float(unmatched_target_cost))
              if allow_unmatched else RejectionPolicy())
    r = shared_assign(cost, policy, tie_tolerance=tie_tolerance)
    # Record how many decisions the tie tolerance changed (compared=False when
    # the tolerance is 0.0).
    cmp = compare_with_v1(cost, policy, r, tie_tolerance)
    return r.matches, r.unmatched_source, r.unmatched_target, r.objective, cmp


def _final_assignment_cost(
    feature_cost: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    prototypes: np.ndarray,
    labels: np.ndarray,
    displacement_scale: float,
    cfg: GraphCutConfig,
) -> np.ndarray:
    all_disp = target[None, :, :] - source[:, None, :]
    selected = prototypes[labels][:, None, :]
    residual = np.linalg.norm(all_disp - selected, axis=2) / max(displacement_scale, cfg.eps)
    residual = np.minimum(residual, cfg.displacement_truncation)
    return feature_cost + cfg.displacement_weight * residual


def prepare_displacement_mrf(
    feature_cost,
    source,
    target,
    config: Optional[GraphCutConfig] = None,
) -> Dict[str, object]:
    """Build the shared MRF once so ICM and GC compare exactly the same energy."""
    cfg = config or GraphCutConfig()
    cfg.validate()
    source = _as_points(source, "source")
    target = _as_points(target, "target")
    raw_cost = _as_cost(feature_cost, len(source), len(target))
    norm_cost, feature_scale = _normalize_cost(raw_cost, cfg.feature_normalization, cfg.eps)
    candidate_indices, candidate_disp, candidate_scores = _candidate_displacements(
        source, target, norm_cost, cfg.candidate_k
    )
    prototypes = _farthest_point_prototypes(
        candidate_disp,
        candidate_scores,
        cfg.max_labels,
        include_zero=cfg.include_zero_label,
        eps=cfg.eps,
    )
    displacement_scale = _robust_displacement_scale(prototypes, source, cfg.eps)
    metric = _label_metric(prototypes, displacement_scale, cfg.displacement_truncation)
    edges = _build_source_graph(source, cfg.k_neighbors, cfg.eps)
    unary, target_choice = _build_unary(
        norm_cost,
        source,
        target,
        candidate_indices,
        prototypes,
        displacement_scale,
        cfg,
    )
    initial_labels = np.argmin(unary, axis=1).astype(np.int64)
    return {
        "config": cfg,
        "source": source,
        "target": target,
        "raw_feature_cost": raw_cost,
        "feature_cost": norm_cost,
        "feature_scale": float(feature_scale),
        "candidate_indices": candidate_indices,
        "target_choice": target_choice,
        "prototypes": prototypes,
        "displacement_scale": float(displacement_scale),
        "label_metric": metric,
        "edges": edges,
        "unary": unary,
        "initial_labels": initial_labels,
    }


def match_displacement_mrf(
    feature_cost,
    source,
    target,
    *,
    optimizer: str = "graph_cut",
    config: Optional[GraphCutConfig] = None,
) -> GraphCutResult:
    """Match point sets with the shared displacement MRF and selected optimiser.

    Parameters
    ----------
    optimizer:
        ``"graph_cut"`` uses alpha-expansion with exact s--t min-cut moves.
        ``"icm"`` uses deterministic coordinate descent on the identical MRF.
    """
    t0 = time.perf_counter()
    prepared = prepare_displacement_mrf(feature_cost, source, target, config)
    prepare_seconds = time.perf_counter() - t0
    result = solve_prepared_displacement_mrf(prepared, optimizer=optimizer)
    result.diagnostics["timing_seconds"].update(
        problem_build=prepare_seconds, total=time.perf_counter() - t0)
    return result


def displacement_problem_summary(prepared: Dict[str, object]) -> Dict[str, object]:
    """Bind the actual problem, order, initial state and effective configuration.

    This summary is not sufficient to reconstruct arrays. Paired runners must
    also persist the arrays (e.g. common_problem.npz), without re-encoding them.
    """
    arrays = {}
    for key in ("source", "target", "raw_feature_cost", "feature_cost", "unary",
                "candidate_indices", "target_choice", "prototypes", "label_metric",
                "initial_labels", "edges"):
        arr = np.ascontiguousarray(prepared[key])
        header = f"{arr.shape}|{arr.dtype.str}".encode()
        arrays[key] = {"shape": list(arr.shape), "dtype": arr.dtype.str,
                       "sha256": hashlib.sha256(header + arr.tobytes()).hexdigest()}
    summary = {"schema_version": "displacement-problem/1.0", "arrays": arrays,
               "config": asdict(prepared["config"]),
               "feature_scale": prepared["feature_scale"],
               "displacement_scale": prepared["displacement_scale"]}
    summary["problem_sha256"] = hashlib.sha256(
        json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return summary


def solve_prepared_displacement_mrf(
    prepared: Dict[str, object], *, optimizer: str = "graph_cut",
) -> GraphCutResult:
    """Solve an already built problem; neither solver rebuilds or changes it.

    Optimisers copy initial_labels. The caller can mark common arrays read-only
    and hand the same object to ICM and GC. Output policy comes from that object.
    """
    t0 = time.perf_counter()
    cfg: GraphCutConfig = prepared["config"]  # type: ignore[assignment]
    unary: np.ndarray = prepared["unary"]  # type: ignore[assignment]
    edges: List[Edge] = prepared["edges"]  # type: ignore[assignment]
    metric: np.ndarray = prepared["label_metric"]  # type: ignore[assignment]
    initial: np.ndarray = prepared["initial_labels"]  # type: ignore[assignment]

    if optimizer == "graph_cut":
        labels, opt = optimize_alpha_expansion(
            unary,
            edges,
            metric,
            lambda_smooth=cfg.lambda_smooth,
            max_cycles=cfg.max_cycles,
            backend=cfg.backend,
            max_networkx_nodes=cfg.max_networkx_nodes,
            submodularity_tol=cfg.submodularity_tol,
            acceptance_tol=cfg.acceptance_tol,
            initial_labels=initial,
        )
    elif optimizer == "icm":
        labels, opt = optimize_icm(
            unary,
            edges,
            metric,
            lambda_smooth=cfg.lambda_smooth,
            max_cycles=cfg.max_cycles,
            initial_labels=initial,
            acceptance_tol=cfg.acceptance_tol,
        )
        opt["backend"] = "coordinate-descent"
        opt["moves"] = 0
        opt["accepted_moves"] = 0
        opt["min_submodularity_margin"] = None
    else:
        raise ValueError("optimizer must be graph_cut or icm")

    solver_seconds = time.perf_counter() - t0
    conversion_start = time.perf_counter()

    # The raw MRF labels predict one target candidate per source but do not
    # impose an all-different constraint.  Record collisions before the final
    # Hungarian projection instead of allowing F1 to hide them.
    target_choice = np.asarray(prepared["target_choice"], dtype=np.int64)
    raw_targets = target_choice[np.arange(len(labels)), labels]
    _, raw_counts = np.unique(raw_targets, return_counts=True)
    raw_collision_excess = int(np.sum(np.maximum(raw_counts - 1, 0)))
    raw_collision_rate = float(raw_collision_excess / max(len(raw_targets), 1))

    final_cost = None
    native = cfg.output_policy == "mrf_target_choice"
    if native:
        # Use the SAME candidate choice that attained U_i(labels[i]). An
        # unrestricted row argmin of the final projection cost can differ.
        # Never deduplicate by target, repair uniqueness or discard collisions.
        matches = [(i, int(j)) for i, j in enumerate(raw_targets)]
        unmatched_s = []
        used_targets = set(raw_targets.tolist())
        unmatched_t = [j for j in range(len(prepared["target"])) if j not in used_targets]
        objective = None  # No assignment problem was solved.
        v2_vs_v1 = {"compared": False, "reason": "terminal projection not applied"}
    else:
        final_cost = _final_assignment_cost(
            prepared["feature_cost"], prepared["source"], prepared["target"],
            prepared["prototypes"], labels, float(prepared["displacement_scale"]), cfg,
        )
        matches, unmatched_s, unmatched_t, objective, v2_vs_v1 = _assignment(
            final_cost,
            allow_unmatched=cfg.allow_unmatched,
            unmatched_source_cost=cfg.unmatched_source_cost,
            unmatched_target_cost=cfg.unmatched_target_cost,
            tie_tolerance=cfg.assignment_tie_atol,
        )

    initial_energy = mrf_energy(initial, unary, edges, metric, cfg.lambda_smooth)
    final_energy = mrf_energy(labels, unary, edges, metric, cfg.lambda_smooth)
    if final_energy > initial_energy + 1e-8:
        raise RuntimeError("optimizer returned an MRF energy worse than initialization")

    final_by_source = {int(i): int(j) for i, j in matches}
    projection_changed = sum(
        1 for i, raw_j in enumerate(raw_targets.tolist())
        if i in final_by_source and final_by_source[i] != int(raw_j)
    )

    _result = GraphCutResult(
        matches=matches,
        unmatched_source=unmatched_s,
        unmatched_target=unmatched_t,
        optimizer=optimizer,
        backend=str(opt["backend"]),
        initial_energy=float(initial_energy),
        final_energy=float(final_energy),
        labels=labels.tolist(),
        prototypes=np.asarray(prepared["prototypes"]).tolist(),
        n_edges=len(edges),
        n_expansion_moves=int(opt.get("moves", 0)),
        n_accepted_moves=int(opt.get("accepted_moves", 0)),
        n_cycles=int(opt.get("cycles", 0)),
        min_submodularity_margin=opt.get("min_submodularity_margin"),
        assignment_objective=None if objective is None else float(objective),
        diagnostics={
            "config": asdict(cfg),
            "output_policy": cfg.output_policy,
            "final_projection_v2_vs_v1": v2_vs_v1,
            "feature_scale": float(prepared["feature_scale"]),
            "displacement_scale": float(prepared["displacement_scale"]),
            "n_labels": int(len(prepared["prototypes"])),
            "n_candidates_per_source": int(min(cfg.candidate_k, len(prepared["target"]))),
            "optimizer_trace": opt,
            "stop_reason": opt["stop_reason"],
            "timing_seconds": {"solver": solver_seconds},
            "projection": (
                "none" if native else ("partial-hungarian" if cfg.allow_unmatched else "hungarian")
            ),
            "raw_target_choice": [int(v) for v in raw_targets.tolist()],
            "raw_unique_targets": int(len(np.unique(raw_targets))),
            "raw_collision_excess": int(raw_collision_excess),
            "raw_collision_rate": float(raw_collision_rate),
            "projection_changed_sources": int(projection_changed),
            "final_one_to_one": bool(
                len({i for i, _ in matches}) == len(matches)
                and len({j for _, j in matches}) == len(matches)
            ),
            "global_optimum_claim": False,
            "exact_statement": (
                "each accepted alpha-expansion binary move is an exact s-t min-cut; "
                "the multi-label solution is approximate; "
                + ("output is target_choice[i, labels[i]], with shared targets permitted"
                   if native else "the final one-to-one projection is approximate")
            ),
        },
    )
    # `final_cost` is a plain attribute, not a dataclass field. As a field,
    # `dataclasses.asdict` would serialise the whole N x M matrix and `repr`
    # would print it (40 x 40 = 4834 characters), and pickle would be 5.5x
    # larger. A hand-written `as_dict()` that excludes it does not protect
    # those generic paths. As a plain attribute, asdict / repr do not see it;
    # callers use it once in-process and must not persist it.
    if final_cost is not None:
        _result.final_cost = final_cost
    if native:
        # Compact evidence for checking the candidate-restricted unary choice;
        # no new feature extraction, label optimisation or target repair.
        candidates = np.asarray(prepared["candidate_indices"])
        _result.diagnostics.update(
            candidate_target_indices=candidates.tolist(),
            candidate_feature_costs=np.take_along_axis(prepared["feature_cost"], candidates, axis=1).tolist(),
            selected_unary_costs=unary[np.arange(len(labels)), labels].tolist(),
            raw_target_choice_definition="target_choice[i, labels[i]]; candidate-restricted unary argmin",
        )
    _result.diagnostics["timing_seconds"].update(
        output_conversion=time.perf_counter() - conversion_start,
        solve_and_convert=time.perf_counter() - t0,
    )
    return _result


__all__ = [
    "GraphCutConfig",
    "GraphCutResult",
    "match_displacement_mrf",
    "mrf_energy",
    "optimize_alpha_expansion",
    "optimize_icm",
    "prepare_displacement_mrf",
    "solve_prepared_displacement_mrf",
    "displacement_problem_summary",
    "solve_binary_submodular",
]
