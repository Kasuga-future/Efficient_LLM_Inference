from __future__ import annotations

import math

from .cache_utils import normalize_keep_counts


def uniform_ratios(num_layers: int, compression_ratio: float) -> list[float]:
    return [float(compression_ratio) for _ in range(num_layers)]


def pyramid_ratios(num_layers: int, compression_ratio: float, beta: float = 20.0) -> list[float]:
    """Return a lower-to-higher layer pyramid schedule for future layer-axis work."""
    if num_layers <= 0:
        return []
    keep = 1.0 - compression_ratio
    min_keep = keep / max(beta, 1.0)
    max_keep = min(1.0, 2.0 * keep - min_keep)
    if num_layers == 1:
        return [compression_ratio]
    keep_rates = [max_keep - (max_keep - min_keep) * i / (num_layers - 1) for i in range(num_layers)]
    return [1.0 - max(0.0, min(1.0, rate)) for rate in keep_rates]


def uniform_keep_counts(num_layers: int, seq_len: int, compression_ratio: float) -> list[int]:
    keep = max(1, round(seq_len * (1.0 - compression_ratio)))
    return [keep for _ in range(num_layers)]


def pyramid_keep_counts(num_layers: int, seq_len: int, compression_ratio: float, beta: float = 20.0) -> list[int]:
    if num_layers <= 0:
        return []
    total_keep = round(seq_len * (1.0 - compression_ratio) * num_layers)
    base_keep = seq_len * (1.0 - compression_ratio)
    min_keep = max(1.0, base_keep / max(beta, 1.0))
    max_keep = min(float(seq_len), 2.0 * base_keep - min_keep)
    if num_layers == 1 or max_keep < min_keep:
        return [round(base_keep)]
    raw = [max_keep - (max_keep - min_keep) * i / (num_layers - 1) for i in range(num_layers)]
    return normalize_keep_counts(raw, total_keep=total_keep, seq_len=seq_len, min_keep=1)


def entropy_to_ratios(
    entropies: list[float],
    compression_ratio: float,
    tau: float = 1.0,
    min_keep_rate: float = 0.05,
) -> list[float]:
    """Convert layer entropies to per-layer compression ratios."""
    if not entropies:
        return []
    weights = [math.exp(tau * float(x)) for x in entropies]
    total = sum(weights)
    avg_keep = 1.0 - compression_ratio
    keep_budget = avg_keep * len(entropies)
    base = min_keep_rate * len(entropies)
    extra = max(0.0, keep_budget - base)
    keep_rates = [min_keep_rate + extra * w / total for w in weights]
    return [1.0 - max(0.0, min(1.0, rate)) for rate in keep_rates]


def entropy_keep_counts(
    entropies: list[float],
    seq_len: int,
    compression_ratio: float,
    tau: float = 1.0,
    min_keep: int = 1,
) -> list[int]:
    if not entropies:
        return []
    weights = [math.exp(tau * float(x)) for x in entropies]
    total = sum(weights)
    num_layers = len(entropies)
    total_keep = round(seq_len * (1.0 - compression_ratio) * num_layers)
    base = min_keep * num_layers
    extra = max(0.0, total_keep - base)
    raw = [min_keep + extra * w / total for w in weights]
    return normalize_keep_counts(raw, total_keep=total_keep, seq_len=seq_len, min_keep=min_keep)


def hybrid_keep_counts(
    pyramid_counts: list[int],
    entropy_counts: list[int],
    seq_len: int,
    compression_ratio: float,
    lambda_: float = 0.5,
) -> list[int]:
    if len(pyramid_counts) != len(entropy_counts):
        raise ValueError("pyramid_counts and entropy_counts must have the same length")
    total_keep = round(seq_len * (1.0 - compression_ratio) * len(pyramid_counts))
    raw = [lambda_ * p + (1.0 - lambda_) * e for p, e in zip(pyramid_counts, entropy_counts)]
    return normalize_keep_counts(raw, total_keep=total_keep, seq_len=seq_len, min_keep=1)
