from __future__ import annotations

import argparse
from pathlib import Path

from common import ROOT, load_inputs
from layerkv.analysis import analyze_layers
from layerkv.plotting import save_heatmap, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Plot cross-layer K/V cosine similarity heatmaps.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--sample-index", type=int, default=0)
    return parser.parse_args()


def matrix_rows(name: str, matrix: list[list[float]]) -> list[dict]:
    rows = []
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            rows.append({"matrix": name, "layer_i": i, "layer_j": j, "cosine_similarity": value})
    return rows


def main():
    args = parse_args()
    model, ids, device = load_inputs(args.model_path, args.dataset_path, args.sample_index, args.prompt_tokens)
    analysis = analyze_layers(model, ids, device)
    write_csv(
        args.output_dir / "layer_similarity.csv",
        matrix_rows("key", analysis.key_similarity) + matrix_rows("value", analysis.value_similarity),
    )
    save_heatmap(args.output_dir / "key_similarity.png", analysis.key_similarity, "Layer-wise Key Similarity", "cosine")
    save_heatmap(args.output_dir / "value_similarity.png", analysis.value_similarity, "Layer-wise Value Similarity", "cosine")


if __name__ == "__main__":
    main()
