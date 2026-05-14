from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers import DynamicCache


@dataclass
class LayerAnalysis:
    entropies: list[float]
    normalized_entropies: list[float]
    key_similarity: list[list[float]]
    value_similarity: list[list[float]]
    layer_lengths: list[int]


def layer_attention_entropy(attentions: tuple[torch.Tensor, ...], eps: float = 1e-12) -> tuple[list[float], list[float]]:
    entropies: list[float] = []
    normalized: list[float] = []
    for attn in attentions:
        probs = attn.detach().float().clamp_min(eps)
        entropy = -(probs * probs.log()).sum(dim=-1)
        entropies.append(float(entropy.mean().item()))
        seq_len = probs.shape[-1]
        denom = torch.log(torch.tensor(float(seq_len), device=probs.device)).clamp_min(eps)
        normalized.append(float((entropy / denom).mean().item()))
    return entropies, normalized


def kv_similarity_matrices(cache) -> tuple[list[list[float]], list[list[float]]]:
    keys = [layer.keys.detach().float() for layer in cache.layers]
    values = [layer.values.detach().float() for layer in cache.layers]
    return _similarity_matrix(keys), _similarity_matrix(values)


def _similarity_matrix(states: list[torch.Tensor]) -> list[list[float]]:
    matrix: list[list[float]] = []
    for left in states:
        row: list[float] = []
        for right in states:
            n = min(left.shape[2], right.shape[2])
            lhs = F.normalize(left[:, :, :n, :].reshape(-1, left.shape[-1]), dim=-1)
            rhs = F.normalize(right[:, :, :n, :].reshape(-1, right.shape[-1]), dim=-1)
            row.append(float((lhs * rhs).sum(dim=-1).mean().item()))
        matrix.append(row)
    return matrix


@torch.no_grad()
def analyze_layers(model, input_ids: torch.Tensor, device: torch.device) -> LayerAnalysis:
    old_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "eager"
    if hasattr(model, "gpt_neox"):
        model.gpt_neox.config._attn_implementation = "eager"
    try:
        outputs = model(
            input_ids=input_ids.to(device).unsqueeze(0),
            use_cache=True,
            past_key_values=DynamicCache(),
            output_attentions=True,
        )
    finally:
        if old_impl is not None:
            model.config._attn_implementation = old_impl
            if hasattr(model, "gpt_neox"):
                model.gpt_neox.config._attn_implementation = old_impl

    entropies, normalized = layer_attention_entropy(tuple(outputs.attentions))
    key_sim, value_sim = kv_similarity_matrices(outputs.past_key_values)
    lengths = [int(layer.keys.shape[2]) for layer in outputs.past_key_values.layers]
    return LayerAnalysis(entropies, normalized, key_sim, value_sim, lengths)
