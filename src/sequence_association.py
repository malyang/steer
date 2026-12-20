"""Common-decoder utilities from pairwise association to full sequences.

Pair matching and tracking are treated as one association continuum: pairwise
matching is the T=2 case, while sequence tracking adds births/deaths, temporal
composition, and optionally divisions.  This module provides the common
assignment heads used for fair L2 comparisons.  Native trackers remain in a
separate L3 view because they may consume richer images or segmentation
hypotheses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .lineage_matching import LineageConfig, LineageResult, match_lineage

Match = Tuple[int, int]
GlobalEdge = Tuple[int, int, int, int]


@dataclass(frozen=True)
class CommonDecoderConfig:
    decoder: str = "partial_hungarian"  # partial_hungarian | lineage_milp
    unmatched_source_cost: float = 1.0
    unmatched_target_cost: float = 1.0
    max_cost: Optional[float] = None
    lineage: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if self.decoder not in {"partial_hungarian", "lineage_milp"}:
            raise ValueError("decoder must be partial_hungarian or lineage_milp")
        if self.unmatched_source_cost < 0 or self.unmatched_target_cost < 0:
            raise ValueError("unmatched costs must be non-negative")
        if self.max_cost is not None and self.max_cost < 0:
            raise ValueError("max_cost must be non-negative")


@dataclass
class PairDecodeResult:
    links: List[Match]
    unmatched_source: List[int]
    unmatched_target: List[int]
    status: str
    objective: Optional[float]
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema_version": "common-pair-decoder/1.0",
            "links": [[int(i), int(j)] for i, j in self.links],
            "unmatched_source": [int(i) for i in self.unmatched_source],
            "unmatched_target": [int(j) for j in self.unmatched_target],
            "status": self.status,
            "objective": None if self.objective is None else float(self.objective),
            "diagnostics": self.diagnostics,
        }


def _as_cost(cost) -> np.ndarray:
    arr = np.asarray(cost, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) == 0:
        raise ValueError(f"cost must be a non-empty 2-D array; got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cost contains NaN or Inf")
    if np.any(arr < -1e-12):
        raise ValueError("cost must be non-negative")
    return np.maximum(arr, 0.0)


def _partial_augmented(cost: np.ndarray, source_penalty: float, target_penalty: float) -> np.ndarray:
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


def decode_partial_hungarian(
    cost,
    *,
    unmatched_source_cost: float = 1.0,
    unmatched_target_cost: float = 1.0,
    max_cost: Optional[float] = None,
) -> PairDecodeResult:
    cost = _as_cost(cost)
    ns, nt = cost.shape
    work = cost.copy()
    if max_cost is not None:
        work = np.where(work <= float(max_cost), work, np.inf)
    finite = work[np.isfinite(work)]
    base = float(np.max(finite)) if finite.size else 1.0
    blocked = max(base, unmatched_source_cost, unmatched_target_cost, 1.0) * (ns + nt + 100.0)
    work = np.where(np.isfinite(work), work, blocked)
    aug = _partial_augmented(work, unmatched_source_cost, unmatched_target_cost)
    rows, cols = linear_sum_assignment(aug)
    links = sorted((int(i), int(j)) for i, j in zip(rows, cols)
                   if i < ns and j < nt and work[i, j] < blocked)
    used_s = {i for i, _ in links}
    used_t = {j for _, j in links}
    return PairDecodeResult(
        links=links,
        unmatched_source=sorted(set(range(ns)) - used_s),
        unmatched_target=sorted(set(range(nt)) - used_t),
        status="optimal",
        objective=float(aug[rows, cols].sum()),
        diagnostics={
            "decoder": "partial_hungarian",
            "one_to_one": True,
            "max_cost": max_cost,
            "unmatched_source_cost": float(unmatched_source_cost),
            "unmatched_target_cost": float(unmatched_target_cost),
        },
    )


def decode_pair(cost, config: Optional[CommonDecoderConfig] = None) -> PairDecodeResult:
    cfg = config or CommonDecoderConfig()
    cfg.validate()
    if cfg.decoder == "partial_hungarian":
        return decode_partial_hungarian(
            cost,
            unmatched_source_cost=cfg.unmatched_source_cost,
            unmatched_target_cost=cfg.unmatched_target_cost,
            max_cost=cfg.max_cost,
        )
    lineage_cfg = LineageConfig(
        birth_penalty=float(cfg.unmatched_target_cost),
        death_penalty=float(cfg.unmatched_source_cost),
        max_cost=cfg.max_cost,
        **dict(cfg.lineage),
    )
    result: LineageResult = match_lineage(cost, lineage_cfg)
    used_s = {i for i, _ in result.links}
    used_t = {j for _, j in result.links}
    return PairDecodeResult(
        links=list(result.links),
        unmatched_source=sorted(set(range(np.asarray(cost).shape[0])) - used_s),
        unmatched_target=sorted(set(range(np.asarray(cost).shape[1])) - used_t),
        status=result.status,
        objective=result.objective,
        diagnostics={"decoder": "lineage_milp", "lineage_result": result.as_dict()},
    )


def assemble_sequence(
    frame_indices: Sequence[int],
    pair_costs: Sequence[np.ndarray],
    config: Optional[CommonDecoderConfig] = None,
) -> Dict[str, object]:
    """Decode every consecutive pair and return a complete sequence graph.

    Any non-optimal lineage status fails closed: no partial sequence graph is
    returned for scoring.  Pairwise matching is exactly the two-frame special
    case of this function.
    """
    cfg = config or CommonDecoderConfig()
    cfg.validate()
    times = [int(t) for t in frame_indices]
    if len(times) < 2 or len(pair_costs) != len(times) - 1:
        raise ValueError("pair_costs must contain one matrix per consecutive frame pair")
    if any(b != a + 1 for a, b in zip(times, times[1:])):
        raise ValueError("frame indices must be consecutive")

    decoded: List[PairDecodeResult] = []
    edges: List[GlobalEdge] = []
    for t0, t1, cost in zip(times, times[1:], pair_costs):
        result = decode_pair(cost, cfg)
        decoded.append(result)
        if result.status not in {"optimal"}:
            return {
                "schema_version": "common-sequence-decoder/1.0",
                "status": "unscored",
                "failed_pair": [t0, t1],
                "pair_status": result.status,
                "edges": None,
                "config": asdict(cfg),
                "pair_results": [row.as_dict() for row in decoded],
            }
        edges.extend((t0, i, t1, j) for i, j in result.links)
    return {
        "schema_version": "common-sequence-decoder/1.0",
        "status": "ok",
        "edges": [list(edge) for edge in edges],
        "config": asdict(cfg),
        "pair_results": [row.as_dict() for row in decoded],
    }


__all__ = [
    "CommonDecoderConfig",
    "PairDecodeResult",
    "assemble_sequence",
    "decode_pair",
    "decode_partial_hungarian",
]
