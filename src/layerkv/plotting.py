from __future__ import annotations

import csv
from pathlib import Path


def require_matplotlib():
    try:
        import matplotlib
    except ModuleNotFoundError:
        return None

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_line_plot(path: Path, x: list[int], series: dict[str, list[float]], title: str, ylabel: str) -> None:
    plt = require_matplotlib()
    if plt is None:
        _save_line_svg(path.with_suffix(".svg"), x, series, title, ylabel)
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, values in series.items():
        ax.plot(x, values, marker="o", label=name)
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_heatmap(path: Path, matrix: list[list[float]], title: str, colorbar_label: str) -> None:
    plt = require_matplotlib()
    if plt is None:
        _save_heatmap_svg(path.with_suffix(".svg"), matrix, title, colorbar_label)
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="viridis", vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Layer")
    fig.colorbar(image, ax=ax, label=colorbar_label)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_bar_plot(path: Path, labels: list[str], values: list[float], title: str, ylabel: str) -> None:
    plt = require_matplotlib()
    if plt is None:
        _save_bar_svg(path.with_suffix(".svg"), labels, values, title, ylabel)
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _svg_header(width: int, height: int) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'


def _text(x: float, y: float, value: str, size: int = 12, anchor: str = "middle") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial" font-size="{size}" text-anchor="{anchor}">{value}</text>'


def _scale(values: list[float], lo: float, hi: float, out_lo: float, out_hi: float) -> list[float]:
    if hi <= lo:
        return [(out_lo + out_hi) / 2 for _ in values]
    return [out_hi - (v - lo) / (hi - lo) * (out_hi - out_lo) for v in values]


def _save_line_svg(path: Path, x: list[int], series: dict[str, list[float]], title: str, ylabel: str) -> None:
    width, height = 760, 430
    left, right, top, bottom = 70, 25, 55, 60
    colors = ["#2f6fed", "#d94b4b", "#2a9d66", "#a45cc4", "#d28a1e"]
    all_values = [float(v) for values in series.values() for v in values]
    lo, hi = min(all_values), max(all_values)
    xs = [left + i * (width - left - right) / max(len(x) - 1, 1) for i in range(len(x))]
    parts = [_svg_header(width, height), '<rect width="100%" height="100%" fill="white"/>']
    parts.append(_text(width / 2, 28, title, 18))
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#444"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#444"/>')
    parts.append(_text(18, height / 2, ylabel, 12, "middle"))
    for idx, (name, values) in enumerate(series.items()):
        ys = _scale([float(v) for v in values], lo, hi, top, height - bottom)
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(xs, ys))
        color = colors[idx % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for px, py in zip(xs, ys):
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')
        parts.append(f'<rect x="{width-right-165}" y="{top+idx*20}" width="12" height="12" fill="{color}"/>')
        parts.append(_text(width - right - 148, top + 11 + idx * 20, name, 12, "start"))
    for i, label in enumerate(x):
        parts.append(_text(xs[i], height - bottom + 20, str(label), 11))
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _color(value: float, lo: float, hi: float) -> str:
    if hi <= lo:
        t = 0.5
    else:
        t = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    r = int(42 + 190 * t)
    g = int(60 + 120 * (1 - abs(t - 0.5) * 2))
    b = int(140 + 70 * (1 - t))
    return f"#{r:02x}{g:02x}{b:02x}"


def _save_heatmap_svg(path: Path, matrix: list[list[float]], title: str, colorbar_label: str) -> None:
    n = len(matrix)
    cell = 42
    width, height = 120 + n * cell, 100 + n * cell
    values = [float(v) for row in matrix for v in row]
    lo, hi = min(values), max(values)
    parts = [_svg_header(width, height), '<rect width="100%" height="100%" fill="white"/>', _text(width / 2, 28, title, 18)]
    for i, row in enumerate(matrix):
        parts.append(_text(42, 75 + i * cell + cell / 2, str(i), 11))
        parts.append(_text(75 + i * cell + cell / 2, 62, str(i), 11))
        for j, value in enumerate(row):
            x = 75 + j * cell
            y = 75 + i * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{_color(float(value), lo, hi)}"/>')
            parts.append(_text(x + cell / 2, y + cell / 2 + 4, f"{float(value):.2f}", 10))
    parts.append(_text(width / 2, height - 18, colorbar_label, 12))
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _save_bar_svg(path: Path, labels: list[str], values: list[float], title: str, ylabel: str) -> None:
    width, height = 820, 430
    left, right, top, bottom = 75, 25, 55, 95
    max_value = max(float(v) for v in values) if values else 1.0
    bar_width = (width - left - right) / max(len(values), 1) * 0.65
    parts = [_svg_header(width, height), '<rect width="100%" height="100%" fill="white"/>', _text(width / 2, 28, title, 18)]
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#444"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#444"/>')
    parts.append(_text(18, height / 2, ylabel, 12))
    for i, (label, value) in enumerate(zip(labels, values)):
        slot = (width - left - right) / max(len(values), 1)
        x = left + i * slot + (slot - bar_width) / 2
        h = float(value) / max_value * (height - top - bottom)
        y = height - bottom - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{h:.1f}" fill="#2f6fed"/>')
        parts.append(_text(x + bar_width / 2, y - 5, f"{float(value):.3g}", 10))
        parts.append(_text(x + bar_width / 2, height - bottom + 28, label, 10))
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
