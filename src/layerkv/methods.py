from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .cache_utils import gather_cache_by_head, topk_indices
from .analysis import layer_attention_entropy
from .layer_budget import entropy_keep_counts, hybrid_keep_counts, pyramid_keep_counts, uniform_keep_counts


@dataclass
class CompressionMethod:
    name: str
    compression_ratio: float = 0.5
    seed: int = 0
    n_sink: int = 4
    window_size: int = 32
    kernel_size: int = 5
    pyramid_beta: float = 20.0
    entropy_tau: float = 1.0
    hybrid_lambda: float = 0.5

    @property
    def needs_attentions(self) -> bool:
        return self.name in {
            "observed_attention",
            "snapkv",
            "tova",
            "pyramidkv",
            "uniform_budget",
            "entropy_budget",
            "pyramid_entropy",
        }

    def compress(self, cache, attentions: tuple[torch.Tensor, ...] | None = None) -> None:
        if self.name in {"full", "full_kv", "none"} or self.compression_ratio <= 0:
            return
        if not (0 <= self.compression_ratio < 1):
            raise ValueError("compression_ratio must be in [0, 1)")

        layers = list(cache.layers)
        keep_counts = self._layer_keep_counts(layers, attentions=attentions)
        generator = torch.Generator(device=layers[0].keys.device)
        generator.manual_seed(int(self.seed))

        for layer_idx, layer in enumerate(layers):
            keys = layer.keys
            values = layer.values
            keep = keep_counts[layer_idx]
            if keep >= keys.shape[2]:
                continue

            indices = self._select_indices(
                layer_idx=layer_idx,
                keys=keys,
                values=values,
                keep=keep,
                attentions=attentions,
                generator=generator,
            )
            layer.keys = gather_cache_by_head(keys, indices)
            layer.values = gather_cache_by_head(values, indices)

    def _layer_keep_counts(self, layers: list, attentions: tuple[torch.Tensor, ...] | None = None) -> list[int]:
        seq_len = int(layers[0].keys.shape[2])
        num_layers = len(layers)

        if self.name in {"pyramidkv"}:
            return pyramid_keep_counts(num_layers, seq_len, self.compression_ratio, self.pyramid_beta)

        if self.name in {"entropy_budget", "pyramid_entropy"}:
            if attentions is None:
                raise ValueError(f"{self.name} requires attentions to compute layer entropy")
            entropies, _ = layer_attention_entropy(attentions)
            entropy_counts = entropy_keep_counts(entropies, seq_len, self.compression_ratio, tau=self.entropy_tau)
            if self.name == "entropy_budget":
                return entropy_counts
            pyramid_counts = pyramid_keep_counts(num_layers, seq_len, self.compression_ratio, self.pyramid_beta)
            return hybrid_keep_counts(
                pyramid_counts,
                entropy_counts,
                seq_len=seq_len,
                compression_ratio=self.compression_ratio,
                lambda_=self.hybrid_lambda,
            )

        return uniform_keep_counts(num_layers, seq_len, self.compression_ratio)

    def _select_indices(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        keep: int,
        attentions: tuple[torch.Tensor, ...] | None,
        generator: torch.Generator,
    ) -> torch.Tensor:
        batch, heads, seq_len, _ = keys.shape

        if self.name == "streaming_llm":
            n_sink = min(self.n_sink, keep, seq_len)
            n_recent = keep - n_sink
            sink = torch.arange(n_sink, device=keys.device)
            recent = torch.arange(seq_len - n_recent, seq_len, device=keys.device) if n_recent > 0 else sink[:0]
            indices = torch.cat([sink, recent]).unique(sorted=True)
            if indices.numel() < keep:
                fill = torch.arange(seq_len, device=keys.device)
                fill = fill[~torch.isin(fill, indices)][: keep - indices.numel()]
                indices = torch.cat([indices, fill]).sort().values
            return indices.view(1, 1, -1).expand(batch, heads, -1)

        scores = self._scores(layer_idx, keys, values, attentions, generator)
        return topk_indices(scores, keep)

    def _scores(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: tuple[torch.Tensor, ...] | None,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if self.name == "random":
            return torch.rand(keys.shape[:-1], generator=generator, device=keys.device, dtype=keys.dtype)
        if self.name == "knorm":
            return -keys.norm(dim=-1)
        if self.name == "vnorm":
            return values.norm(dim=-1)

        if attentions is None:
            raise ValueError(f"{self.name} requires output_attentions=True during prefill")
        attn = attentions[layer_idx].detach().to(keys.device)
        if attn.shape[1] != keys.shape[1]:
            attn = attn.view(attn.shape[0], keys.shape[1], -1, attn.shape[-2], attn.shape[-1]).mean(2)

        if self.name == "observed_attention":
            denom = torch.arange(attn.shape[-1], 0, -1, device=attn.device, dtype=attn.dtype)
            return attn.sum(dim=-2) / denom

        if self.name == "tova":
            return attn[:, :, -1, :]

        if self.name in {"snapkv", "pyramidkv", "uniform_budget", "entropy_budget", "pyramid_entropy"}:
            window = min(max(1, self.window_size), max(1, keys.shape[2] - 1))
            if keys.shape[2] <= 2:
                return attn.mean(dim=-2)
            old_scores = attn[:, :, -window:, : -window].mean(dim=-2)
            if old_scores.shape[-1] >= self.kernel_size:
                old_scores = F.avg_pool1d(
                    old_scores,
                    kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2,
                    stride=1,
                )[..., : old_scores.shape[-1]]
            pad_value = old_scores.max().item() if old_scores.numel() else 1.0
            return F.pad(old_scores, (0, window), value=pad_value)

        raise ValueError(f"Unknown compression method: {self.name}")


def list_methods() -> list[str]:
    return [
        "full",
        "random",
        "knorm",
        "vnorm",
        "streaming_llm",
        "observed_attention",
        "tova",
        "snapkv",
        "pyramidkv",
        "uniform_budget",
        "entropy_budget",
        "pyramid_entropy",
    ]


def build_method(name: str, **kwargs) -> CompressionMethod:
    name = name.lower().strip()
    aliases: dict[str, str] = {
        "full_kv": "full",
        "none": "full",
        "streaming": "streaming_llm",
        "observed": "observed_attention",
        "snap": "snapkv",
        "pyramid": "pyramidkv",
        "uniform": "uniform_budget",
        "entropy": "entropy_budget",
        "hybrid": "pyramid_entropy",
        "pyramid+entropy": "pyramid_entropy",
    }
    name = aliases.get(name, name)
    if name not in list_methods():
        raise ValueError(f"Unknown method {name!r}. Available: {', '.join(list_methods())}")
    return CompressionMethod(name=name, **kwargs)
