from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from layerkv.cache_utils import set_seed
from layerkv.data import tokenize_pg19_sample
from layerkv.evaluate import evaluate_method
from layerkv.methods import build_method, list_methods


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PG-19 KV-cache compression benchmark for Pythia-70M.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "full",
            "uniform_budget",
            "pyramidkv",
            "entropy_budget",
            "pyramid_entropy",
            "knorm",
            "streaming_llm",
            "snapkv",
        ],
    )
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--eval-tokens", type=int, default=64)
    parser.add_argument("--generated-tokens", type=int, default=64)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--n-sink", type=int, default=4)
    parser.add_argument("--pyramid-beta", type=float, default=20.0)
    parser.add_argument("--entropy-tau", type=float, default=1.0)
    parser.add_argument("--hybrid-lambda", type=float, default=0.5)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    return parser.parse_args()


def load_model(model_path: Path, device: torch.device, dtype_name: str):
    dtype = torch.float16 if dtype_name == "float16" and device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, torch.finfo(dtype).bits // 8


def main() -> None:
    args = parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, dtype_bytes = load_model(args.model_path, device, args.dtype)

    needed_tokens = args.prompt_tokens + max(args.eval_tokens, args.generated_tokens) + 1
    token_ids = tokenize_pg19_sample(
        tokenizer=tokenizer,
        dataset_path=args.dataset_path,
        sample_index=args.sample_index,
        min_tokens=needed_tokens,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.methods:
        method = build_method(
            name,
            compression_ratio=0.0 if name in {"full", "full_kv", "none"} else args.compression_ratio,
            seed=args.seed,
            n_sink=args.n_sink,
            window_size=args.window_size,
            kernel_size=args.kernel_size,
            pyramid_beta=args.pyramid_beta,
            entropy_tau=args.entropy_tau,
            hybrid_lambda=args.hybrid_lambda,
        )
        print(f"running {method.name} on {device} ...", flush=True)
        result = evaluate_method(
            model=model,
            token_ids=token_ids,
            method=method,
            prompt_tokens=args.prompt_tokens,
            eval_tokens=args.eval_tokens,
            generated_tokens=args.generated_tokens,
            device=device,
            dtype_bytes=dtype_bytes,
        )
        results.append(result.to_dict())
        print(
            f"{result.method}: ppl={result.ppl:.3f}, "
            f"ttft={result.ttft_seconds:.4f}s, tpot={result.tpot_seconds:.4f}s, "
            f"kv={result.kv_megabytes:.2f}MiB",
            flush=True,
        )

    json_path = args.output_dir / "summary.json"
    csv_path = args.output_dir / "summary.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
