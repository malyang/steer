"""Single partial-assignment decoder shared by the ``+H`` / ``+ICM`` / ``+GC`` heads.

## Why this module exists

The ``+H``, ``+ICM`` and ``+GC`` heads must share one decoder, one
normalisation, one rejection threshold and one tie policy; otherwise their
comparison no longer measures the effect of changing the optimiser head alone.
Earlier code had three separate implementations:

  - ``steerable_assignment.partial_hungarian`` (augmenting path)
  - ``graph_cut_matching._assignment`` (an equivalent but independent augmenting path)
  - ``methods._hungarian`` (strict maximum-cardinality assignment only, with no
    partial path at all)

The third was the source of a semantic mismatch: ``+H`` used strict
maximum-cardinality assignment while ``+ICM`` / ``+GC`` used dummy-augmented
assignment.

## Only tau is identifiable

For a matching M the augmented objective is

    J(M) = sum_{(i,j) in M} C_ij + c_src*(n_s - |M|) + c_tgt*(n_t - |M|)
         = c_src*n_s + c_tgt*n_t + sum_{(i,j) in M} (C_ij - c_src - c_tgt)

Therefore only the sum ``tau = c_src + c_tgt`` affects the chosen matching;
``c_src`` and ``c_tgt`` are individually unidentifiable. A cost-0.60 edge flips
at exactly ``tau = 0.60`` and any split of that sum between the two sides
(0.25/0.25, 0.05/0.45, 0.45/0.05, 0.00/0.50) gives identical results.

With symmetric ``p = 1.0`` the effective threshold is ``tau = 2.0``, while the
largest observed true edge cost is 0.807 (2.48 times smaller), so keeping a true
edge is always cheaper than dropping it and ``allow_unmatched`` is inert under
the default configuration.

The API therefore exposes ``tau`` as the single parameter and does not offer
two separately tunable knobs. Only the lineage model (where the asymmetric
birth/death costs are separately identifiable) allows specifying both sides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import math

from scipy.optimize import linear_sum_assignment

Match = Tuple[int, int]

__all__ = ["RejectionPolicy", "AssignmentResult", "assign", "DECODER_VERSION"]

# Decoder implementation version; incremented on semantic changes.
DECODER_VERSION = "partial-assignment/1.0"


@dataclass(frozen=True)
class RejectionPolicy:
    """Shared rejection policy.

    ``tau=None`` means strict maximum-cardinality assignment; otherwise tau is a
    dimensionless threshold applied to costs already normalised by the shared
    scale.
    """

    tau: Optional[float] = None
    source_cost: Optional[float] = None      # lineage model: asymmetric birth/death
    target_cost: Optional[float] = None

    def __post_init__(self) -> None:
        asym = self.source_cost is not None or self.target_cost is not None
        if asym and self.tau is not None:
            raise ValueError("tau and (source_cost, target_cost) are mutually exclusive: "
                             "tau already is their sum")
        if asym and (self.source_cost is None or self.target_cost is None):
            raise ValueError("asymmetric mode requires both source_cost and target_cost")
        for name in ("tau", "source_cost", "target_cost"):
            v = getattr(self, name)
            if v is not None and (not np.isfinite(v) or v < 0):
                raise ValueError(f"{name} must be a finite non-negative value; got {v!r}")

    @property
    def allows_rejection(self) -> bool:
        return self.tau is not None or self.source_cost is not None

    def halves(self) -> Tuple[float, float]:
        """Return ``(c_src, c_tgt)``; symmetric case splits tau equally."""
        if self.source_cost is not None:
            return float(self.source_cost), float(self.target_cost)
        if self.tau is None:
            raise ValueError("strict policy has no rejection penalty")
        return float(self.tau) / 2.0, float(self.tau) / 2.0

    def as_dict(self) -> Dict[str, object]:
        c_src, c_tgt = self.halves() if self.allows_rejection else (None, None)
        return {"mode": "partial" if self.allows_rejection else "strict",
                "tau": None if not self.allows_rejection else c_src + c_tgt,
                "source_cost": c_src, "target_cost": c_tgt,
                "decoder_version": DECODER_VERSION}


@dataclass
class AssignmentResult:
    """Complete, self-consistent result of one assignment.

    The four fields are always produced together, avoiding the inconsistency
    where only ``matches`` was overwritten while the remaining fields kept
    stale values.
    """

    matches: List[Match]
    unmatched_source: List[int]
    unmatched_target: List[int]
    objective: float
    n_source: int
    n_target: int
    policy: Dict[str, object] = field(default_factory=dict)

    @property
    def structural_dummies(self) -> int:
        """Unmatched count forced by the cardinality difference even under strict assignment."""
        return abs(self.n_source - self.n_target)

    @property
    def optional_drops(self) -> int:
        """Optional drops beyond the structural lower bound."""
        return int(min(self.n_source, self.n_target) - len(self.matches))

    def diagnostics(self) -> Dict[str, object]:
        """Diagnostic fields for the assignment record."""
        return {"matched_cardinality": len(self.matches),
                "n_source": self.n_source, "n_target": self.n_target,
                "n_unmatched_source": len(self.unmatched_source),
                "n_unmatched_target": len(self.unmatched_target),
                "structural_dummies": self.structural_dummies,
                "optional_drops": self.optional_drops,
                "objective": self.objective, **self.policy}


def _augmented(cost: np.ndarray, c_src: float, c_tgt: float) -> np.ndarray:
    """(ns+nt) x (nt+ns) birth/death augmented matrix.

    Top-left: true costs; top-right diagonal: source drop penalty c_src;
    bottom-left diagonal: target drop penalty c_tgt; bottom-right: 0 (dummy to
    dummy); elsewhere ``big`` to forbid illegal pairings.
    """
    ns, nt = cost.shape
    finite = cost[np.isfinite(cost)]
    base = float(np.max(finite)) if finite.size else 1.0
    big = max(base, c_src, c_tgt, 1.0) * (ns + nt + 10.0)
    aug = np.full((ns + nt, nt + ns), big, dtype=np.float64)
    aug[:ns, :nt] = cost
    aug[ns:, nt:] = 0.0
    aug[np.arange(ns), nt + np.arange(ns)] = c_src
    aug[ns + np.arange(nt), np.arange(nt)] = c_tgt
    return aug


def assign(cost: Sequence[Sequence[float]], policy: RejectionPolicy,
           tie_tolerance: float = 0.0) -> AssignmentResult:
    """Shared decoding entry point for every head.

    Tie policy: delegated to ``scipy.optimize.linear_sum_assignment``, which is
    deterministic for a given matrix; all heads calling the same function share
    the same tie policy. Callers must not shuffle or reorder the cost matrix.

    ``tie_tolerance``: the matrix itself can vary in its last bits with
    irrelevant numerical perturbations (LUT resolution, GPU model, BLAS
    version), so determinism "for a given matrix" is not determinism "for the
    same problem". Rounding the cost to ``tie_tolerance`` before solving removes
    sub-tolerance discrimination: on fragile cases, unquantised solving gave
    13-26 distinct assignments under sub-ulp perturbations, while quantising
    to 1e-9 converged to a single assignment in every case.

    ``tie_tolerance=0.0`` (default) preserves the exact original behaviour.
    A tolerance of 1e-9 was chosen within the safe window ``[1e-15, 4.23e-07)``
    measured on 2,582 cases: it hits the true-tie cases and no near-tie
    intervals. Ties remaining after quantisation are still resolved by scipy.

    Note: invariance under quantisation is an empirical property; if scipy is
    upgraded, re-validate.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError(f"cost matrix must be a non-empty 2-D array; got shape={cost.shape}")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix contains non-finite values")
    tie_tolerance = float(tie_tolerance)
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise ValueError(f"tie_tolerance must be a finite non-negative number; got {tie_tolerance!r}")
    ns, nt = cost.shape
    # Quantisation happens before objective computation: the reported objective
    # is always the value under the original costs (quantisation only decides
    # which edges are selected).
    solve_cost = np.round(cost / tie_tolerance) if tie_tolerance > 0.0 else cost

    if policy.allows_rejection:
        c_src, c_tgt = policy.halves()
        aug = _augmented(cost, c_src, c_tgt)
        # The rejection path must be quantised too, on the same scale as the
        # penalties, so the whole augmented matrix is rounded.
        solve_aug = np.round(aug / tie_tolerance) if tie_tolerance > 0.0 else aug
        rows, cols = linear_sum_assignment(solve_aug)
        matches = sorted((int(i), int(j)) for i, j in zip(rows, cols) if i < ns and j < nt)
        objective = float(aug[rows, cols].sum())          # objective from original costs
    else:
        rows, cols = linear_sum_assignment(solve_cost)
        matches = sorted((int(i), int(j)) for i, j in zip(rows, cols))
        objective = float(cost[rows, cols].sum())         # objective from original costs

    used_s = {i for i, _ in matches}
    used_t = {j for _, j in matches}
    return AssignmentResult(
        matches=matches,
        unmatched_source=sorted(set(range(ns)) - used_s),
        unmatched_target=sorted(set(range(nt)) - used_t),
        objective=objective,
        n_source=ns,
        n_target=nt,
        policy=policy.as_dict(),
    )


def compare_with_v1(cost: Sequence[Sequence[float]], policy: RejectionPolicy,
                    result: AssignmentResult, tie_tolerance: float) -> Dict[str, object]:
    """Final-projection diagnostic: how many pairs differ from the unquantised solve.

    With ``tie_tolerance > 0`` the cost matrix is quantised; the number of
    decisions changed relative to ``tie_tolerance = 0`` depends on whether this
    particular matrix has sub-tolerance gaps. The comparison recomputes the
    solution with tolerance 0 on the same cost and policy and reports the
    difference.

    Only called at the final projection of the three heads (once per frame
    pair); comparing at every candidate angle would double the cost, so the
    angle-search stage is not compared. With ``tie_tolerance == 0`` no
    comparison is made and ``compared = False``.
    """
    tol = float(tie_tolerance)
    if tol == 0.0:
        return {"v2_vs_v1_compared": False}
    v1 = assign(cost, policy, tie_tolerance=0.0)
    got, ref = set(map(tuple, result.matches)), set(map(tuple, v1.matches))
    return {"v2_vs_v1_compared": True,
            "v2_vs_v1_changed_pairs": len(got - ref),
            # Only count got-ref: under rejection decoding the pairs dropped
            # only by v2 would be missed without the second term.
            "v2_vs_v1_dropped_pairs": len(ref - got),
            "v2_vs_v1_objective_delta": float(result.objective - v1.objective)}
