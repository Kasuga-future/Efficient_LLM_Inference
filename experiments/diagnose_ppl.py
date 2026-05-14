from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from transformers import logging

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiment import load_model
from layerkv.cache_utils import set_seed
from layerkv.data import tokenize_pg19_sample
from layerkv.evaluate import direct_continuation_nll, evaluate_method
from layerkv.methods import build_method
from layerkv.plotting import write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Compare direct teacher-forcing PPL and cache-incremental PPL.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "diagnostics")
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--eval-tokens", type=int, default=32)
    parser.add_argument("--generated-tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, dtype_bytes = load_model(args.model_path, device, args.dtype)
    max_needed = max(args.prompt_tokens) + max(args.eval_tokens, args.generated_tokens) + 1
    full_method = build_method("full", compression_ratio=0.0, seed=args.seed)

    rows: list[dict] = []
    for sample_idx in args.sample_indices:
        token_ids = tokenize_pg19_sample(tokenizer, args.dataset_path, sample_idx, max_needed)
        for prompt_tokens in args.prompt_tokens:
            print(f"diagnose sample={sample_idx} prompt={prompt_tokens}", flush=True)
            direct_nll = direct_continuation_nll(model, token_ids, prompt_tokens, args.eval_tokens, device)
            cache_result = evaluate_method(
                model=model,
                token_ids=token_ids,
                method=full_method,
                prompt_tokens=prompt_tokens,
                eval_tokens=args.eval_tokens,
                generated_tokens=args.generated_tokens,
                device=device,
                dtype_bytes=dtype_bytes,
            )
            rows.append(
                {
                    "sample_index": sample_idx,
                    "prompt_tokens": prompt_tokens,
                    "eval_tokens": args.eval_tokens,
                    "direct_nll": direct_nll,
                    "cache_nll": cache_result.nll,
                    "abs_nll_diff": abs(direct_nll - cache_result.nll),
                    "direct_ppl": math.exp(min(direct_nll, 20.0)),
                    "cache_ppl": cache_result.ppl,
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "ppl_diagnosis.csv", rows)
    (args.output_dir / "ppl_diagnosis.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
