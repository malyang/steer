"""Sequence-level metrics for given-detection CTC linking.

The always-available metrics in this module are edge micro precision/recall/F1
and division-event metrics on a complete sequence graph.  When ``traccuracy``
is installed, the same graph is additionally evaluated with its CTC/AOGM
implementation.  We intentionally do not call those values the official CTC
leaderboard score: detections are shared with ground truth and the official CTC
binary evaluator is not invoked here.
"""
from __future__ import annotations

import contextlib
import io
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

GlobalEdge = Tuple[int, int, int, int]
SCHEMA_VERSION = "ctc-sequence-metrics/1.0"


def _edge_set(edges: Iterable[GlobalEdge]) -> set[GlobalEdge]:
    out = set()
    for edge in edges:
        if len(edge) != 4:
            raise ValueError(f"sequence edge must have four fields, got {edge!r}")
        t0, a, t1, b = map(int, edge)
        if t1 != t0 + 1:
            raise ValueError(f"non-consecutive sequence edge: {edge!r}")
        out.add((t0, a, t1, b))
    return out


def edge_micro_metrics(gt_edges: Iterable[GlobalEdge], pred_edges: Iterable[GlobalEdge]) -> Dict[str, float]:
    gt, pred = _edge_set(gt_edges), _edge_set(pred_edges)
    tp, fp, fn = len(gt & pred), len(pred - gt), len(gt - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "n_gt_edges": len(gt), "n_pred_edges": len(pred)}


def _children(edges: set[GlobalEdge]):
    by_parent = defaultdict(set)
    for t0, a, t1, b in edges:
        by_parent[(t0, a)].add((t1, b))
    return by_parent


def division_metrics(gt_edges: Iterable[GlobalEdge], pred_edges: Iterable[GlobalEdge]) -> Dict[str, object]:
    """Report source-event and exact-child-set division metrics.

    A source event is positive when a node has two or more outgoing children.
    The exact event additionally requires the predicted child set to equal the
    ground-truth child set.  Cases without a GT division return ``applicable``
    false and ``f1`` null so downstream code cannot average in artificial zeros.
    """
    gt, pred = _edge_set(gt_edges), _edge_set(pred_edges)
    gt_children, pred_children = _children(gt), _children(pred)
    gt_sources = {src for src, children in gt_children.items() if len(children) >= 2}
    pred_sources = {src for src, children in pred_children.items() if len(children) >= 2}
    tp = len(gt_sources & pred_sources)
    fp = len(pred_sources - gt_sources)
    fn = len(gt_sources - pred_sources)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_tp = sum(
        src in pred_sources and pred_children[src] == gt_children[src]
        for src in gt_sources
    )
    return {
        "endpoint_definition": "division-source-event; exact child set reported separately",
        "applicable": bool(gt_sources),
        # Applicability is a property of the GT denominator.  A method
        # that hallucinates a division on division-free GT still contributes
        # an FP count, but it must not create a synthetic F1=0 endpoint.
        "precision": float(precision) if gt_sources else None,
        "recall": float(recall) if gt_sources else None,
        "f1": float(f1) if gt_sources else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "n_gt_events": len(gt_sources), "n_pred_events": len(pred_sources),
        "exact_child_set_recall": exact_tp / len(gt_sources) if gt_sources else None,
    }


def _validate_nodes(frames: Sequence[Mapping], edges: set[GlobalEdge]) -> None:
    known = {(int(frame["frame_index"]), int(label))
             for frame in frames for label in frame["labels"]}
    for t0, a, t1, b in edges:
        if (t0, a) not in known or (t1, b) not in known:
            raise ValueError(f"edge references an unknown detection: {(t0, a, t1, b)!r}")


def _traccuracy_metrics(frames, gt_edges, pred_edges) -> Dict[str, object]:
    try:
        import networkx as nx
        from traccuracy import TrackingGraph
        from traccuracy.matchers import Matched
        from traccuracy.matchers._base import Matcher
        from traccuracy.metrics import CTCMetrics, DivisionMetrics
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}

    # traccuracy requires positive INTEGER node ids (_tracking_graph.py:340).
    # The previous f"t{t}_l{label}" string ids raised on construction and, because
    # that construction sat outside both guards below, took the whole run with it.
    # One injective (frame, label) -> int table is built once and shared by both
    # graphs, so the identity matcher below stays valid.
    node_ids: Dict[tuple, int] = {}
    for frame in frames:
        t = int(frame["frame_index"])
        for label in frame["labels"]:
            key = (t, int(label))
            if key not in node_ids:
                node_ids[key] = len(node_ids) + 1  # positive, contiguous

    def node(t, label):
        return node_ids[(int(t), int(label))]

    def build(edges, name):
        graph = nx.DiGraph()
        for frame in frames:
            t = int(frame["frame_index"])
            for label, xy in zip(frame["labels"], frame["points"]):
                graph.add_node(node(t, label), t=t, x=float(xy[0]), y=float(xy[1]),
                               segmentation_id=int(label))
        for t0, a, t1, b in edges:
            graph.add_edge(node(t0, a), node(t1, b))
        return TrackingGraph(graph, name=name)

    # Graph construction is INSIDE the guard: this diagnostic is documented as
    # optional, so no failure of it may propagate into a lane whose primary
    # metrics have already been computed.
    try:
        gt_graph, pred_graph = build(gt_edges, "gt"), build(pred_edges, "pred")
        mapping = [(key, key) for key in gt_graph.graph.nodes]
    except Exception as exc:
        return {"status": "failed", "stage": "graph_construction",
                "error": f"{type(exc).__name__}: {exc}"}

    class IdentitySequenceMatcher(Matcher):
        # `_compute_mapping` must return list[tuple[gt_node, pred_node]]; the base
        # class wraps it as Matched(gt, pred, mapping, self.info). Returning a
        # Matched here (as this did) makes the base try to unpack it:
        # "TypeError: 'Matched' object is not iterable".
        _matching_type = "one-to-one"

        def _compute_mapping(self, gt_graph, pred_graph):
            return mapping

    try:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            matched = IdentitySequenceMatcher().compute_mapping(gt_graph, pred_graph)
            ctc_obj = CTCMetrics().compute(matched)
            div_obj = DivisionMetrics().compute(matched)
        ctc = dict(getattr(ctc_obj, "results", ctc_obj) or {})
        div = dict(getattr(div_obj, "results", div_obj) or {})
        return {
            "status": "ok", "ctc": ctc, "division": div,
            "stderr_tail": stderr.getvalue()[-2000:],
            "interpretation": (
                "CTC/AOGM semantics via traccuracy on shared ground-truth detections; "
                "DET is trivial and this is not an end-to-end leaderboard score or an "
                "invocation of the official CTC binary evaluator."
            ),
        }
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def evaluate_sequence(frames: Sequence[Mapping], gt_edges: Iterable[GlobalEdge],
                      pred_edges: Iterable[GlobalEdge], *, use_traccuracy: bool = True) -> Dict[str, object]:
    gt, pred = _edge_set(gt_edges), _edge_set(pred_edges)
    _validate_nodes(frames, gt)
    _validate_nodes(frames, pred)
    out: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "scope": "given detections; full-sequence linking",
        "edge_micro": edge_micro_metrics(gt, pred),
        "division": division_metrics(gt, pred),
        "n_frames": len(frames),
        "det_is_trivial": True,
        "metric_names": {
            "edge_micro_f1": "unweighted full-sequence edge micro-F1 (not official CTC LNK)",
            "traccuracy": "optional CTC/AOGM implementation under shared detections",
        },
    }
    out["traccuracy"] = _traccuracy_metrics(frames, gt, pred) if use_traccuracy else {"status": "disabled"}
    return out


__all__ = ["SCHEMA_VERSION", "division_metrics", "edge_micro_metrics", "evaluate_sequence"]
