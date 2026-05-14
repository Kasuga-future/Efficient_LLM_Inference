from __future__ import annotations

import argparse
import json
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
from layerkv.evaluate import evaluate_method
from layerkv.methods import build_method
from layerkv.plotting import save_bar_plot, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Baseline KV-cache compression methods.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "base_methods")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full", "random", "knorm", "streaming_llm", "snapkv"],
        help="Baseline methods to run.",
    )
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--eval-tokens", type=int, default=8)
    parser.add_argument("--generated-tokens", type=int, default=8)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--n-sink", type=int, default=4)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, dtype_bytes = load_model(args.model_path, device, args.dtype)
    needed = args.prompt_tokens + max(args.eval_tokens, args.generated_tokens) + 1
    token_ids = tokenize_pg19_sample(tokenizer, args.dataset_path, args.sample_index, needed)

    rows = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.methods:
        method = build_method(
            name,
            compression_ratio=0.0 if name in {"full", "full_kv", "none"} else args.compression_ratio,
            seed=args.seed,
            n_sink=args.n_sink,
            window_size=args.window_size,
            kernel_size=args.kernel_size,
        )
        print(f"baseline {method.name}", flush=True)
        row = evaluate_method(
            model=model,
            token_ids=token_ids,
            method=method,
            prompt_tokens=args.prompt_tokens,
            eval_tokens=args.eval_tokens,
            generated_tokens=args.generated_tokens,
            device=device,
            dtype_bytes=dtype_bytes,
        ).to_dict()
        rows.append(row)

    write_csv(args.output_dir / "baseline_results.csv", rows)
    (args.output_dir / "baseline_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    save_bar_plot(
        args.output_dir / "baseline_ppl.png",
        [row["method"] for row in rows],
        [float(row["ppl"]) for row in rows],
        "Baseline PPL",
        "PPL",
    )
    save_bar_plot(
        args.output_dir / "baseline_tpot.png",
        [row["method"] for row in rows],
        [float(row["tpot_seconds"]) for row in rows],
        "Baseline TPOT",
        "seconds/token",
    )


if __name__ == "__main__":
    main()
