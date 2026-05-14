from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

from layerkv.data import tokenize_pg19_sample


def load_inputs(model_path: Path, dataset_path: Path, sample_index: int, prompt_tokens: int):
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32)
    model.to(device)
    model.eval()
    token_ids = tokenize_pg19_sample(tokenizer, dataset_path, sample_index, prompt_tokens)
    return model, token_ids[:prompt_tokens], device
