from __future__ import annotations

import argparse
import csv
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
    parser = argparse.ArgumentParser(description="Layer-axis compression experiment and small ablation.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "layer_axis")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--eval-tokens", type=int, default=16)
    parser.add_argument("--generated-tokens", type=int, default=16)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.25, 0.5])
    parser.add_argument("--taus", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    return parser.parse_args()


def run_one(model, token_ids, device, dtype_bytes, args, method_name, ratio, tau=1.0, lambda_=0.5):
    method = build_method(
        method_name,
        compression_ratio=0.0 if method_name == "full" else ratio,
        seed=args.seed,
        window_size=32,
        kernel_size=5,
        pyramid_beta=20.0,
        entropy_tau=tau,
        hybrid_lambda=lambda_,
    )
    result = evaluate_method(
        model=model,
        token_ids=token_ids,
        method=method,
        prompt_tokens=args.prompt_tokens,
        eval_tokens=args.eval_tokens,
        generated_tokens=args.generated_tokens,
        device=device,
        dtype_bytes=dtype_bytes,
    ).to_dict()
    result["entropy_tau"] = tau
    result["hybrid_lambda"] = lambda_
    return result


def main():
    args = parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, dtype_bytes = load_model(args.model_path, device, args.dtype)
    needed = args.prompt_tokens + max(args.eval_tokens, args.generated_tokens) + 1
    token_ids = tokenize_pg19_sample(tokenizer, args.dataset_path, args.sample_index, needed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    main_methods = ["full", "uniform_budget", "pyramidkv", "entropy_budget", "pyramid_entropy"]
    rows = []
    for method_name in main_methods:
        print(f"main {method_name}", flush=True)
        rows.append(run_one(model, token_ids, device, dtype_bytes, args, method_name, args.compression_ratio))

    ablation_rows = []
    for ratio in args.ratios:
        for method_name in ["uniform_budget", "pyramidkv", "entropy_budget", "pyramid_entropy"]:
            print(f"ratio ablation {method_name} r={ratio}", flush=True)
            ablation_rows.append(run_one(model, token_ids, device, dtype_bytes, args, method_name, ratio))
    for tau in args.taus:
        print(f"tau ablation tau={tau}", flush=True)
        ablation_rows.append(run_one(model, token_ids, device, dtype_bytes, args, "entropy_budget", args.compression_ratio, tau=tau))
    for lambda_ in args.lambdas:
        print(f"lambda ablation lambda={lambda_}", flush=True)
        ablation_rows.append(run_one(model, token_ids, device, dtype_bytes, args, "pyramid_entropy", args.compression_ratio, lambda_=lambda_))

    write_csv(args.output_dir / "main_results.csv", rows)
    write_csv(args.output_dir / "ablation_results.csv", ablation_rows)
    (args.output_dir / "main_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output_dir / "ablation_results.json").write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")
    save_bar_plot(
        args.output_dir / "main_ppl.png",
        [row["method"] for row in rows],
        [float(row["ppl"]) for row in rows],
        "Layer-axis PPL",
        "PPL",
    )
    save_bar_plot(
        args.output_dir / "main_tpot.png",
        [row["method"] for row in rows],
        [float(row["tpot_seconds"]) for row in rows],
        "Layer-axis TPOT",
        "seconds/token",
    )


if __name__ == "__main__":
    main()
