#!/usr/bin/env python3
"""
Division-aware lineage matching between two consecutive frames.

Why this module exists
----------------------
``match_hungarian`` and ``match_mrf_icm`` both produce a **one-to-one**
assignment.  A dividing cell, however, has *two* daughters in the next frame,
so a one-to-one solver can match at most one of them: the second ground-truth
edge is **structurally unmatchable**, no matter how good the descriptor is.
Bacterial lineage ground truth already contains those division edges (fields
``D``/``E``), so link recall reported with a one-to-one solver is depressed by
construction.

This module adds a solver that can assign a mother to **two** daughters, and
reports division-aware metrics alongside link metrics.

Formulation (exact ILP, solved with HiGHS via :func:`scipy.optimize.milp`)
-------------------------------------------------------------------------
Binary variables

  ``x[i,j]``  source ``i`` is linked to target ``j``
  ``a[i]``    source ``i`` has at least one child   (``a=0`` ⇒ death/exit)
  ``d[i]``    source ``i`` divides (has exactly two children)

subject to

  (C1)  ``sum_j x[i,j] - a[i] - d[i] = 0``   for every source ``i``
  (C2)  ``d[i] - a[i] <= 0``                 division implies at least one child
  (C3)  ``sum_i x[i,j] <= 1``                every target has at most one mother

so ``sum_j x[i,j] ∈ {0,1,2}`` and equals ``2`` exactly when ``d[i]=1``.

Objective (minimised)

  ``sum_ij (c[i,j] - birth) x[i,j]  -  death * sum_i a[i]  +  division * sum_i d[i]``

which is the linear form of

  ``sum(matched cost) + death*(#unmatched sources) + birth*(#unmatched targets)
    + division*(#divisions)``

up to the constant ``death*N1 + birth*N2`` (reported as ``objective_offset``).

Setting ``allow_division=False`` fixes ``d[i]=0`` and the problem degenerates
to a linear assignment; with a large enough ``death``/``birth`` budget it then
reproduces :func:`src.matching.match_hungarian` (checked in the test-suite).

Every solve returns an explicit ``status`` — ``optimal`` / ``infeasible`` /
``timeout`` / ``invalid_incumbent`` / ``heuristic`` / ``fallback_greedy`` — and failures are never
silently swallowed.  ``heuristic`` and ``fallback_greedy`` are diagnostic-only
outputs; callers must not score them unless an explicit override is recorded in
the experiment configuration.
The additive ``has_feasible_incumbent`` certificate distinguishes a legal
time-limited solution from no solution; ``evaluate_lineage`` remains
optimal-only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    _HAVE_MILP = True
except Exception:  # pragma: no cover - very old SciPy
    _HAVE_MILP = False

SCHEMA_VERSION = "lineage-matching/1.0"

__all__ = [
    "LineageConfig", "LineageResult", "match_lineage",
    "evaluate_lineage", "SCHEMA_VERSION",
]


# ══════════════════════════════════════════════════════════════════════
# Schema
# ══════════════════════════════════════════════════════════════════════

@dataclass
class LineageConfig:
    """All constraints and penalties, serialisable to/from JSON."""
    allow_division: bool = True
    max_children: int = 2          # biological divisions are binary
    division_penalty: float = 0.35  # cost charged for using a division
    death_penalty: float = 1.0      # cost of leaving a source unmatched
    birth_penalty: float = 1.0      # cost of leaving a target unmatched
    max_cost: Optional[float] = None  # forbid links with cost above this
    time_limit_s: float = 60.0
    solver: str = "milp"           # "milp" | "greedy"

    def to_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump({"schema_version": SCHEMA_VERSION, **asdict(self)}, fh, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "LineageConfig":
        with open(path) as fh:
            raw = json.load(fh)
        raw.pop("schema_version", None)
        return cls(**raw)


@dataclass
class LineageResult:
    """Output of a division-aware solve."""
    links: List[Tuple[int, int]] = field(default_factory=list)     # (src, tgt)
    divisions: List[Tuple[int, Tuple[int, int]]] = field(default_factory=list)
    deaths: List[int] = field(default_factory=list)                # sources with no child
    births: List[int] = field(default_factory=list)                # targets with no mother
    status: str = "optimal"
    objective: Optional[float] = None
    objective_offset: float = 0.0
    solver: str = "milp"
    seconds: float = 0.0
    message: str = ""
    # Additive evidence only: scoring retains the optimal-only rule.
    has_feasible_incumbent: bool = False
    mip_gap: Optional[float] = None
    mip_dual_bound: Optional[float] = None
    timing_seconds: Dict[str, float] = field(default_factory=dict)

    @property
    def n_divisions(self) -> int:
        return len(self.divisions)

    def as_dict(self) -> Dict:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        d["n_divisions"] = self.n_divisions
        # JSON-friendly: tuples -> lists
        d["links"] = [[int(a), int(b)] for a, b in self.links]
        d["divisions"] = [[int(m), [int(x), int(y)]] for m, (x, y) in self.divisions]
        return d


# ══════════════════════════════════════════════════════════════════════
# Solver
# ══════════════════════════════════════════════════════════════════════

def _as_cost(cost) -> np.ndarray:
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2 or min(c.shape) == 0:
        raise ValueError(f"cost must be a non-empty 2-D array; got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("cost contains NaN or Inf")
    return c


def _assemble(links: Sequence[Tuple[int, int]], n_src: int, n_tgt: int):
    """Split a set of (src,tgt) edges into links/divisions/deaths/births."""
    children: Dict[int, List[int]] = {}
    for s, t in links:
        children.setdefault(int(s), []).append(int(t))
    divisions, deaths = [], []
    for i in range(n_src):
        ch = sorted(children.get(i, []))
        if len(ch) == 0:
            deaths.append(i)
        elif len(ch) >= 2:
            divisions.append((i, (ch[0], ch[1])))
    used = {int(t) for _, t in links}
    births = [j for j in range(n_tgt) if j not in used]
    return divisions, deaths, births


def _greedy(cost: np.ndarray, cfg: LineageConfig):
    """Deterministic fallback: Hungarian first, then one extra daughter each."""
    n1, n2 = cost.shape
    work = cost.copy()
    if cfg.max_cost is not None:
        work = np.where(work <= cfg.max_cost, work, np.inf)
    finite = np.isfinite(work)
    big = (np.nanmax(work[finite]) + 1.0) if finite.any() else 1.0
    r, c = linear_sum_assignment(np.where(finite, work, big * 10))
    links = [(int(i), int(j)) for i, j in zip(r, c)
             if finite[i, j] and work[i, j] <= cfg.death_penalty + cfg.birth_penalty]
    if cfg.allow_division and cfg.max_children >= 2:
        taken = {j for _, j in links}
        have = {i for i, _ in links}
        # cheapest remaining target per already-linked source, if it pays off
        for i in sorted(have):
            cand = [(work[i, j], j) for j in range(n2)
                    if j not in taken and finite[i, j]]
            if not cand:
                continue
            cval, j = min(cand)
            if cval + cfg.division_penalty < cfg.birth_penalty:
                links.append((int(i), int(j)))
                taken.add(j)
    return sorted(links)


def match_lineage(cost, config: Optional[LineageConfig] = None) -> LineageResult:
    """Solve one frame-pair assignment allowing mother→two-daughter divisions.

    Parameters
    ----------
    cost : array (N_src, N_tgt) — non-negative matching cost.
    config : LineageConfig

    Returns
    -------
    LineageResult with an explicit ``status``.
    """
    import time as _time
    cfg = config or LineageConfig()
    c = _as_cost(cost)
    n1, n2 = c.shape
    t0 = _time.perf_counter()

    if cfg.max_children not in (1, 2):
        raise ValueError("max_children must be 1 or 2 (binary fission)")
    allow_div = bool(cfg.allow_division and cfg.max_children == 2)

    if cfg.solver == "greedy" or not _HAVE_MILP:
        links = _greedy(c, cfg)
        div, dea, bir = _assemble(links, n1, n2)
        return LineageResult(
            links=links, divisions=div, deaths=dea, births=bir,
            status="fallback_greedy" if not _HAVE_MILP else "heuristic",
            solver="greedy", seconds=_time.perf_counter() - t0,
            has_feasible_incumbent=True,
            message=("scipy.optimize.milp unavailable; deterministic greedy "
                     "fallback is diagnostic-only") if not _HAVE_MILP else
                    "explicit deterministic greedy solver; diagnostic-only",
        )

    # ---- variables: x (n1*n2), a (n1), d (n1) --------------------------
    nx = n1 * n2
    nv = nx + 2 * n1
    obj = np.zeros(nv, dtype=np.float64)
    obj[:nx] = (c - cfg.birth_penalty).ravel()
    obj[nx:nx + n1] = -cfg.death_penalty
    obj[nx + n1:] = cfg.division_penalty
    offset = cfg.death_penalty * n1 + cfg.birth_penalty * n2

    ub = np.ones(nv)
    if cfg.max_cost is not None:                    # forbid over-budget links
        ub[:nx] = np.where(c.ravel() <= cfg.max_cost, 1.0, 0.0)
    if not allow_div:
        ub[nx + n1:] = 0.0                          # d[i] = 0  ⇒ pure assignment

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for i in range(n1):                             # (C1) equality
        for j in range(n2):
            rows.append(r); cols.append(i * n2 + j); vals.append(1.0)
        rows.append(r); cols.append(nx + i); vals.append(-1.0)
        rows.append(r); cols.append(nx + n1 + i); vals.append(-1.0)
        lo.append(0.0); hi.append(0.0); r += 1
    for i in range(n1):                             # (C2) d <= a
        rows.append(r); cols.append(nx + n1 + i); vals.append(1.0)
        rows.append(r); cols.append(nx + i); vals.append(-1.0)
        lo.append(-np.inf); hi.append(0.0); r += 1
    for j in range(n2):                             # (C3) target capacity 1
        for i in range(n1):
            rows.append(r); cols.append(i * n2 + j); vals.append(1.0)
        lo.append(-np.inf); hi.append(1.0); r += 1

    from scipy.sparse import coo_matrix
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsc()

    solver_start = _time.perf_counter()
    res = milp(
        c=obj,
        constraints=LinearConstraint(A, np.asarray(lo), np.asarray(hi)),
        integrality=np.ones(nv),
        bounds=Bounds(np.zeros(nv), ub),
        options={"time_limit": float(cfg.time_limit_s), "presolve": True},
    )
    secs = _time.perf_counter() - t0
    solver_seconds = _time.perf_counter() - solver_start
    timing = {"problem_build": solver_start - t0, "solver": solver_seconds}
    def finite_result(name):
        value = getattr(res, name, None)
        return float(value) if value is not None and np.isfinite(value) else None

    evidence = dict(mip_gap=finite_result("mip_gap"),
                    mip_dual_bound=finite_result("mip_dual_bound"), timing_seconds=timing)

    if res.x is None:
        status = "infeasible" if res.status == 2 else (
            "timeout" if res.status == 1 else "failed")
        return LineageResult(status=status, solver="milp", seconds=secs,
                             objective_offset=offset,
                             **evidence,
                             message=str(getattr(res, "message", "")))

    # A time limit may return a valid incumbent, no incumbent, or only an invalid
    # vector. Certify *all* integer/event variables and constraints before rounding.
    values = np.asarray(res.x, dtype=np.float64)
    rounded = np.rint(values)
    feasible = (values.shape == (nv,) and np.all(np.isfinite(values))
                and np.all(np.abs(values - rounded) <= 1e-6)
                and np.all(rounded >= 0) and np.all(rounded <= ub)
                and np.all(A @ rounded >= np.asarray(lo) - 1e-6)
                and np.all(A @ rounded <= np.asarray(hi) + 1e-6))
    if not feasible:
        return LineageResult(status="invalid_incumbent", solver="milp", seconds=secs,
                             objective_offset=offset, **evidence,
                             message="returned vector fails integrality/bounds/lineage constraints")
    xv = rounded[:nx].reshape(n1, n2)
    links = sorted((int(i), int(j)) for i, j in zip(*np.where(xv > 0.5)))
    div, dea, bir = _assemble(links, n1, n2)
    status = "optimal" if res.status == 0 else ("timeout" if res.status == 1 else "suboptimal")
    timing.update(output_conversion=_time.perf_counter() - t0 - secs,
                  total=_time.perf_counter() - t0)
    return LineageResult(
        links=links, divisions=div, deaths=dea, births=bir, status=status,
        objective=float(res.fun) + offset if res.fun is not None else None,
        objective_offset=offset, solver="milp", seconds=secs,
        has_feasible_incumbent=True, **evidence,
        message=str(getattr(res, "message", "")),
    )


# ══════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════

def _prf(tp: int, fp: int, fn: int, *, applicable: Optional[bool] = None,
         scored: bool = True) -> Dict[str, object]:
    """Precision/recall/F1 with the ground-truth applicability convention.

    Applicability is determined by the ground-truth denominator (``tp+fn``),
    never by a method's own predictions.  Non-optimal lineage outputs are kept
    as diagnostics but are not scored.
    """
    if applicable is None:
        applicable = bool(tp + fn)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    visible = bool(applicable and scored)
    return {
        "applicable": bool(applicable),
        "precision": float(p) if visible else None,
        "recall": float(r) if visible else None,
        "f1": float(f) if visible else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
    }


def evaluate_lineage(result: LineageResult,
                     gt_links: Sequence[Tuple[int, int]],
                     mask_src_idx: Sequence[int] = (),
                     mask_tgt_idx: Sequence[int] = (),
                     apply_mask: bool = True,
                     predicted_links: Optional[Sequence[Tuple[int, int]]] = None,
                     ) -> Dict[str, Dict[str, float]]:
    """Link-level and division-level metrics against ground-truth edges.

    ``gt_links`` is the full edge list, *including* both daughter edges of a
    division.  A ground-truth *division* is any source appearing twice.

    Symmetric ambiguity mask: when upstream lineage records contain
    contradictory division claims (the same track claimed by two parents), the
    fix is not to simply delete ground-truth edges, which would demote the
    other parent's claimed division to an ordinary single link. Instead, every
    link touching a masked source/target is removed from both the prediction
    and the ground truth, and division events touching those components are
    removed from both numerator and denominator.

    ``apply_mask=False`` disables the mask (strict mutual-claim, no mask); in
    that case alternative predictions that were rejected count as errors, an
    explicit convention rather than a neutral choice.
    """
    # If `predicted_links` is given explicitly, use it (the caller has already
    # normalised it).
    raw_links = result.links if predicted_links is None else predicted_links
    pred = {(int(a), int(b)) for a, b in raw_links}
    gt = {(int(a), int(b)) for a, b in gt_links}
    ms, mt = set(int(i) for i in mask_src_idx), set(int(j) for j in mask_tgt_idx)
    n_masked_gt = n_masked_pred = 0
    if apply_mask and (ms or mt):
        def keep(e):
            return e[0] not in ms and e[1] not in mt
        n_masked_gt = sum(1 for e in gt if not keep(e))
        n_masked_pred = sum(1 for e in pred if not keep(e))
        gt = {e for e in gt if keep(e)}        # symmetric removal on both sides
        pred = {e for e in pred if keep(e)}
    solver_scored = result.status == "optimal"
    link = _prf(
        len(pred & gt), len(pred - gt), len(gt - pred),
        applicable=bool(gt), scored=solver_scored,
    )

    def divs(edges):
        by: Dict[int, List[int]] = {}
        for s, t in edges:
            by.setdefault(s, []).append(t)
        return {s: tuple(sorted(v)[:2]) for s, v in by.items() if len(v) >= 2}

    gd, pd_ = divs(gt), divs(pred)
    tp = sum(1 for s, pair in pd_.items() if s in gd and gd[s] == pair)
    division = _prf(
        tp, len(pd_) - tp, len(gd) - tp,
        applicable=bool(gd), scored=solver_scored,
    )
    division["definition"] = "exact-two-child-set"
    division["n_gt_divisions"] = len(gd)
    division["n_pred_divisions"] = len(pd_)
    return {"link": link, "division": division, "status": result.status,
            "scored": solver_scored,
            "score_reason": None if solver_scored else
                f"solver status {result.status!r} is diagnostic-only",
            "mask": {"applied": bool(apply_mask and (ms or mt)),
                     "n_masked_sources": len(ms), "n_masked_targets": len(mt),
                     "n_gt_edges_removed": n_masked_gt,
                     "n_pred_edges_removed": n_masked_pred}}
