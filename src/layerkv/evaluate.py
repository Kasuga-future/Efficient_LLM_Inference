from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from .cache_utils import estimate_cache_stats, sync_device
from .methods import CompressionMethod


@dataclass
class EvalResult:
    method: str
    compression_ratio: float
    prompt_tokens: int
    eval_tokens: int
    generated_tokens: int
    ppl: float
    nll: float
    ttft_seconds: float
    tpot_seconds: float
    throughput_tokens_per_second: float
    prefill_seconds: float
    compression_seconds: float
    decode_seconds: float
    kv_tokens: int
    kv_megabytes: float
    avg_decode_attention_flops: float
    layer_lengths: str

    def to_dict(self) -> dict:
        return asdict(self)


def _prefill(model, input_ids: torch.Tensor, method: CompressionMethod):
    old_impl = _set_attention_impl(model, "eager") if method.needs_attentions else None
    kwargs = {
        "input_ids": input_ids,
        "use_cache": True,
        "past_key_values": DynamicCache(),
    }
    if method.needs_attentions:
        kwargs["output_attentions"] = True
    try:
        return model(**kwargs)
    finally:
        if old_impl is not None:
            _set_attention_impl(model, old_impl)


def _set_attention_impl(model, impl: str | None) -> str | None:
    old_impl = getattr(model.config, "_attn_implementation", None)
    if impl is not None:
        model.config._attn_implementation = impl
        if hasattr(model, "gpt_neox"):
            model.gpt_neox.config._attn_implementation = impl
    return old_impl


@torch.no_grad()
def evaluate_method(
    model,
    token_ids: torch.Tensor,
    method: CompressionMethod,
    prompt_tokens: int,
    eval_tokens: int,
    generated_tokens: int,
    device: torch.device,
    dtype_bytes: int,
) -> EvalResult:
    ids = token_ids.to(device)
    if ids.ndim != 1:
        ids = ids.view(-1)
    needed = prompt_tokens + max(eval_tokens, generated_tokens) + 1
    if ids.numel() < needed:
        raise ValueError(f"Need at least {needed} tokens, got {ids.numel()}")

    prompt = ids[:prompt_tokens].unsqueeze(0)
    sync_device(device)
    start = time.perf_counter()
    outputs = _prefill(model, prompt, method)
    sync_device(device)
    prefill_seconds = time.perf_counter() - start

    cache = outputs.past_key_values
    attentions = tuple(outputs.attentions) if getattr(outputs, "attentions", None) is not None else None

    sync_device(device)
    start = time.perf_counter()
    method.compress(cache, attentions=attentions)
    sync_device(device)
    compression_seconds = time.perf_counter() - start

    nll = _continuation_nll(
        model=model,
        cache=copy.deepcopy(cache),
        first_logits=outputs.logits[:, -1, :],
        ids=ids,
        prompt_tokens=prompt_tokens,
        eval_tokens=eval_tokens,
        device=device,
    )

    speed = _measure_generation_speed(
        model=model,
        cache=copy.deepcopy(cache),
        first_logits=outputs.logits[:, -1, :],
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        device=device,
    )

    stats = estimate_cache_stats(cache, dtype_bytes=dtype_bytes)
    ppl = float(math.exp(min(nll, 20.0)))
    return EvalResult(
        method=method.name,
        compression_ratio=float(method.compression_ratio),
        prompt_tokens=int(prompt_tokens),
        eval_tokens=int(eval_tokens),
        generated_tokens=int(generated_tokens),
        ppl=ppl,
        nll=float(nll),
        ttft_seconds=float(prefill_seconds + compression_seconds),
        tpot_seconds=float(speed["tpot_seconds"]),
        throughput_tokens_per_second=float(generated_tokens / max(speed["total_seconds"] + prefill_seconds + compression_seconds, 1e-12)),
        prefill_seconds=float(prefill_seconds),
        compression_seconds=float(compression_seconds),
        decode_seconds=float(speed["decode_seconds"]),
        kv_tokens=int(stats.kv_tokens),
        kv_megabytes=float(stats.kv_bytes / (1024**2)),
        avg_decode_attention_flops=float(stats.avg_decode_attention_flops),
        layer_lengths=";".join(str(x) for x in stats.layer_lengths),
    )


@torch.no_grad()
def direct_continuation_nll(
    model,
    token_ids: torch.Tensor,
    prompt_tokens: int,
    eval_tokens: int,
    device: torch.device,
) -> float:
    ids = token_ids.to(device)
    if ids.ndim != 1:
        ids = ids.view(-1)
    needed = prompt_tokens + eval_tokens
    if ids.numel() < needed:
        raise ValueError(f"Need at least {needed} tokens, got {ids.numel()}")

    seq = ids[:needed].unsqueeze(0)
    logits = model(input_ids=seq, use_cache=False).logits.float()
    pred_logits = logits[:, prompt_tokens - 1 : prompt_tokens + eval_tokens - 1, :].reshape(eval_tokens, -1)
    targets = ids[prompt_tokens : prompt_tokens + eval_tokens]
    return float(F.cross_entropy(pred_logits, targets).item())


@torch.no_grad()
def _continuation_nll(
    model,
    cache,
    first_logits: torch.Tensor,
    ids: torch.Tensor,
    prompt_tokens: int,
    eval_tokens: int,
    device: torch.device,
) -> float:
    losses: list[torch.Tensor] = []
    logits = first_logits
    for offset in range(eval_tokens):
        target = ids[prompt_tokens + offset].view(1).to(device)
        losses.append(F.cross_entropy(logits.float(), target))
        prev = target.view(1, 1)
        logits = model(
            input_ids=prev,
            use_cache=True,
            past_key_values=cache,
            cache_position=torch.tensor([prompt_tokens + offset], device=device),
        ).logits[:, -1, :]
    return float(torch.stack(losses).mean().item())


@torch.no_grad()
def _measure_generation_speed(
    model,
    cache,
    first_logits: torch.Tensor,
    prompt_tokens: int,
    generated_tokens: int,
    device: torch.device,
) -> dict[str, float]:
    if generated_tokens <= 1:
        return {"decode_seconds": 0.0, "tpot_seconds": 0.0, "total_seconds": 0.0}

    next_token = first_logits.argmax(dim=-1, keepdim=True)
    sync_device(device)
    start = time.perf_counter()
    for step in range(generated_tokens - 1):
        outputs = model(
            input_ids=next_token,
            use_cache=True,
            past_key_values=cache,
            cache_position=torch.tensor([prompt_tokens + step], device=device),
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync_device(device)
    decode_seconds = time.perf_counter() - start
    return {
        "decode_seconds": float(decode_seconds),
        "tpot_seconds": float(decode_seconds / max(generated_tokens - 1, 1)),
        "total_seconds": float(decode_seconds),
    }
