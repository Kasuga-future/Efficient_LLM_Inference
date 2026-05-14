from __future__ import annotations

import argparse
import json
import sys
import statistics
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
from layerkv.plotting import save_line_plot, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep prompt lengths and PG-19 samples without changing the model.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "length_sweep")
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full", "streaming_llm", "snapkv", "uniform_budget", "pyramidkv", "entropy_budget", "pyramid_entropy"],
    )
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--eval-tokens", type=int, default=16)
    parser.add_argument("--generated-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    return parser.parse_args()


def average_by_length(rows: list[dict], metric: str) -> dict[str, list[float]]:
    lengths = sorted({int(row["prompt_tokens"]) for row in rows})
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    series: dict[str, list[float]] = {}
    for method in methods:
        values = []
        for length in lengths:
            group = [float(row[metric]) for row in rows if row["method"] == method and int(row["prompt_tokens"]) == length]
            values.append(sum(group) / len(group))
        series[method] = values
    return series


def summarize(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    lengths = sorted({int(row["prompt_tokens"]) for row in rows})
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    for length in lengths:
        full_group = [row for row in rows if row["method"] == "full" and int(row["prompt_tokens"]) == length]
        full_ppl = statistics.mean(float(row["ppl"]) for row in full_group) if full_group else float("nan")
        for method in methods:
            group = [row for row in rows if row["method"] == method and int(row["prompt_tokens"]) == length]
            if not group:
                continue
            ppls = [float(row["ppl"]) for row in group]
            tpots = [float(row["tpot_seconds"]) for row in group]
            kvs = [float(row["kv_megabytes"]) for row in group]
            flops = [float(row["avg_decode_attention_flops"]) for row in group]
            summary.append(
                {
                    "method": method,
                    "prompt_tokens": length,
                    "num_samples": len(group),
                    "ppl_mean": statistics.mean(ppls),
                    "ppl_std": statistics.stdev(ppls) if len(ppls) > 1 else 0.0,
                    "ppl_delta_vs_full": statistics.mean(ppls) - full_ppl,
                    "tpot_mean": statistics.mean(tpots),
                    "tpot_std": statistics.stdev(tpots) if len(tpots) > 1 else 0.0,
                    "kv_megabytes_mean": statistics.mean(kvs),
                    "avg_decode_attention_flops_mean": statistics.mean(flops),
                }
            )
    return summary


def main():
    args = parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, dtype_bytes = load_model(args.model_path, device, args.dtype)
    max_needed = max(args.prompt_tokens) + max(args.eval_tokens, args.generated_tokens) + 1
    sample_tokens = {
        sample_idx: tokenize_pg19_sample(tokenizer, args.dataset_path, sample_idx, max_needed)
        for sample_idx in args.sample_indices
    }

    rows: list[dict] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sample_idx in args.sample_indices:
        for prompt_tokens in args.prompt_tokens:
            for method_name in args.methods:
                method = build_method(
                    method_name,
                    compression_ratio=0.0 if method_name in {"full", "full_kv", "none"} else args.compression_ratio,
                    seed=args.seed,
                    window_size=args.window_size,
                    kernel_size=args.kernel_size,
                )
                print(f"sample={sample_idx} prompt={prompt_tokens} method={method.name}", flush=True)
                result = evaluate_method(
                    model=model,
                    token_ids=sample_tokens[sample_idx],
                    method=method,
                    prompt_tokens=prompt_tokens,
                    eval_tokens=args.eval_tokens,
                    generated_tokens=args.generated_tokens,
                    device=device,
                    dtype_bytes=dtype_bytes,
                ).to_dict()
                result["sample_index"] = sample_idx
                rows.append(result)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    write_csv(args.output_dir / "length_sweep_results.csv", rows)
    write_csv(args.output_dir / "length_sweep_summary.csv", summarize(rows))
    (args.output_dir / "length_sweep_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lengths = sorted({int(row["prompt_tokens"]) for row in rows})
    save_line_plot(
        args.output_dir / "ppl_by_length.png",
        lengths,
        average_by_length(rows, "ppl"),
        "PPL by Prompt Length",
        "PPL",
    )
    save_line_plot(
        args.output_dir / "tpot_by_length.png",
        lengths,
        average_by_length(rows, "tpot_seconds"),
        "TPOT by Prompt Length",
        "seconds/token",
    )
    save_line_plot(
        args.output_dir / "kv_by_length.png",
        lengths,
        average_by_length(rows, "kv_megabytes"),
        "KV Cache by Prompt Length",
        "MiB",
    )


if __name__ == "__main__":
    main()
