from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass
class CacheStats:
    layer_lengths: list[int]
    kv_tokens: int
    kv_bytes: int
    avg_decode_attention_flops: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_cache_layers(cache) -> list:
    if not hasattr(cache, "layers"):
        raise TypeError(f"Expected a transformers Cache with .layers, got {type(cache)!r}")
    return list(cache.layers)


def cache_lengths(cache) -> list[int]:
    return [int(layer.keys.shape[2]) for layer in get_cache_layers(cache)]


def estimate_cache_stats(cache, dtype_bytes: int = 2) -> CacheStats:
    layers = get_cache_layers(cache)
    if not layers:
        return CacheStats([], 0, 0, 0.0)

    lengths = cache_lengths(cache)
    first = layers[0].keys
    _, num_heads, _, head_dim = first.shape
    kv_tokens = int(sum(lengths) * num_heads)
    kv_bytes = int(sum(lengths) * 2 * num_heads * head_dim * dtype_bytes)
    avg_len = sum(lengths) / max(len(lengths), 1)
    avg_decode_attention_flops = float(len(lengths) * num_heads * 4 * avg_len * head_dim)
    return CacheStats(lengths, kv_tokens, kv_bytes, avg_decode_attention_flops)


def gather_cache_by_head(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    gather_index = indices.unsqueeze(-1).expand(-1, -1, -1, tensor.shape[-1])
    return tensor.gather(2, gather_index).contiguous()


def topk_indices(scores: torch.Tensor, keep: int) -> torch.Tensor:
    seq_len = scores.shape[-1]
    keep = max(1, min(int(keep), seq_len))
    indices = scores.topk(keep, dim=-1).indices
    return indices.sort(dim=-1).values


def normalize_keep_counts(
    raw_counts: Iterable[float],
    total_keep: int,
    seq_len: int,
    min_keep: int = 1,
) -> list[int]:
    counts = [float(x) for x in raw_counts]
    if not counts:
        return []

    total_keep = int(max(len(counts) * min_keep, min(total_keep, len(counts) * seq_len)))
    floors = [max(min_keep, min(seq_len, int(math.floor(x)))) for x in counts]
    diff = total_keep - sum(floors)
    fractions = [x - math.floor(x) for x in counts]

    if diff > 0:
        order = sorted(range(len(counts)), key=lambda i: fractions[i], reverse=True)
        cursor = 0
        while diff > 0 and any(value < seq_len for value in floors):
            i = order[cursor % len(order)]
            if diff <= 0:
                break
            if floors[i] < seq_len:
                floors[i] += 1
                diff -= 1
            cursor += 1
    elif diff < 0:
        order = sorted(range(len(counts)), key=lambda i: fractions[i])
        cursor = 0
        while diff < 0 and any(value > min_keep for value in floors):
            i = order[cursor % len(order)]
            if diff >= 0:
                break
            if floors[i] > min_keep:
                floors[i] -= 1
                diff += 1
            cursor += 1

    return floors
