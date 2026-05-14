from __future__ import annotations

import argparse
from pathlib import Path

from common import ROOT, load_inputs
from layerkv.analysis import analyze_layers
from layerkv.layer_budget import entropy_keep_counts, hybrid_keep_counts, pyramid_keep_counts, uniform_keep_counts
from layerkv.plotting import save_line_plot, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Plot layer-wise KV budget curves.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--compression-ratio", type=float, default=0.5)
    parser.add_argument("--entropy-tau", type=float, default=1.0)
    parser.add_argument("--hybrid-lambda", type=float, default=0.5)
    parser.add_argument("--pyramid-beta", type=float, default=20.0)
    return parser.parse_args()


def main():
    args = parse_args()
    model, ids, device = load_inputs(args.model_path, args.dataset_path, args.sample_index, args.prompt_tokens)
    analysis = analyze_layers(model, ids, device)
    num_layers = len(analysis.entropies)
    seq_len = int(ids.numel())
    uniform = uniform_keep_counts(num_layers, seq_len, args.compression_ratio)
    pyramid = pyramid_keep_counts(num_layers, seq_len, args.compression_ratio, args.pyramid_beta)
    entropy = entropy_keep_counts(analysis.entropies, seq_len, args.compression_ratio, tau=args.entropy_tau)
    hybrid = hybrid_keep_counts(pyramid, entropy, seq_len, args.compression_ratio, lambda_=args.hybrid_lambda)
    layers = list(range(num_layers))
    rows = []
    for i in layers:
        rows.append(
            {
                "layer": i,
                "uniform": uniform[i],
                "pyramid": pyramid[i],
                "entropy": entropy[i],
                "pyramid_entropy": hybrid[i],
            }
        )
    write_csv(args.output_dir / "layer_budget_curve.csv", rows)
    save_line_plot(
        args.output_dir / "layer_budget_curve.png",
        layers,
        {"uniform": uniform, "pyramid": pyramid, "entropy": entropy, "pyramid_entropy": hybrid},
        "Layer-wise KV Budget",
        "Kept KV tokens",
    )


if __name__ == "__main__":
    main()
