from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import ROOT, load_inputs
from layerkv.analysis import analyze_layers
from layerkv.plotting import save_line_plot, write_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Plot layer-wise attention entropy.")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent / "models" / "pythia-70m")
    parser.add_argument("--dataset-path", type=Path, default=ROOT.parent / "models" / "pg19_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--sample-index", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    model, ids, device = load_inputs(args.model_path, args.dataset_path, args.sample_index, args.prompt_tokens)
    analysis = analyze_layers(model, ids, device)
    layers = list(range(len(analysis.entropies)))
    rows = [
        {"layer": i, "entropy": e, "normalized_entropy": n}
        for i, (e, n) in enumerate(zip(analysis.entropies, analysis.normalized_entropies))
    ]
    write_csv(args.output_dir / "layer_entropy.csv", rows)
    save_line_plot(
        args.output_dir / "layer_entropy.png",
        layers,
        {"entropy": analysis.entropies, "normalized_entropy": analysis.normalized_entropies},
        "Layer-wise Attention Entropy",
        "Entropy",
    )
    (args.output_dir / "layer_analysis.json").write_text(json.dumps(analysis.__dict__, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
