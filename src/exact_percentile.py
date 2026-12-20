"""Exact positive-cost p95 without torch.quantile's 2**24 element limit.

Small inputs retain the original native arithmetic. Above the native limit,
two exact order statistics implement the same mathematical linear percentile;
the rank and interpolation are evaluated in float64 and rounded to the input
dtype. No approximate sampling, histogram or top-k truncation is used.
"""
from __future__ import annotations

import math
import torch

NATIVE_QUANTILE_LIMIT = 2 ** 24


def normalize_positive_p95(cost, eps=1e-8, *, diagnostics=False):
    if not isinstance(cost, torch.Tensor) or cost.dtype not in (torch.float32, torch.float64):
        raise TypeError('p95 cost must be a float32 or float64 tensor')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('p95 eps must be finite and positive')
    if not bool(torch.isfinite(cost).all()):
        raise ValueError('p95 cost must contain only finite values')
    positive = cost[cost > eps]
    n = positive.numel()
    details = {'n_positive': n}
    if n == 0:
        result = torch.zeros_like(cost)
        details.update(path='empty', scale=None)
        return (result, details) if diagnostics else result
    if n <= NATIVE_QUANTILE_LIMIT:
        scale = torch.quantile(positive, 0.95)
        details['path'] = 'unchanged_native_small'
    else:
        rank = 0.95 * (n - 1)
        low, high = math.floor(rank), math.ceil(rank)
        fraction = rank - low
        a = torch.kthvalue(positive, low + 1).values
        b = a if low == high else torch.kthvalue(positive, high + 1).values
        scale = torch.lerp(a.to(torch.float64), b.to(torch.float64), fraction).to(cost.dtype)
        details.update(path='two_exact_order_statistics', rank_zero_based_float64=rank,
                       low_zero_based=low, high_zero_based=high, fraction=fraction)
        if diagnostics: details.update(low_value=float(a), high_value=float(b))
    result = cost / torch.clamp(scale, min=eps)
    if diagnostics:
        details['scale'] = float(scale)
        return result, details
    return result
