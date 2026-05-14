from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_from_disk


def load_pg19_text(dataset_path: str | Path, sample_index: int = 0) -> str:
    dataset = load_from_disk(str(dataset_path))
    if sample_index >= len(dataset):
        raise IndexError(f"sample_index={sample_index} but dataset has {len(dataset)} rows")
    row = dataset[int(sample_index)]
    return str(row["text"])


def tokenize_pg19_sample(
    tokenizer,
    dataset_path: str | Path,
    sample_index: int,
    min_tokens: int,
) -> torch.Tensor:
    dataset = load_from_disk(str(dataset_path))
    texts: list[str] = []
    idx = int(sample_index)
    while idx < len(dataset):
        texts.append(str(dataset[idx]["text"]))
        ids = tokenizer("\n\n".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
        if ids.numel() >= min_tokens:
            return ids[:min_tokens].contiguous()
        idx += 1
    raise ValueError(f"PG-19 sample text is too short: need {min_tokens} tokens, got {ids.numel()}")
