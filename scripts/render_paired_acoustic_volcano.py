"""Render the approved compact volcano style from the existing statistical results."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import plot_cough_type_difference_nature as plot


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clear_intervals(start, end, blocked):
    current = start
    for low, high in sorted(blocked):
        low, high = max(start, low), min(end, high)
        if high <= current or low >= end:
            continue
        if low > current:
            yield current, low
        current = max(current, high)
    if current < end:
        yield current, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.input]
    before = {p.name: sha256(p) for p in paths}
    table = plot.load_source_data(paths[0])
    assert len(table) == 92
    significant_count = int(table["is_fdr_significant"].sum())
    plot.set_nature_style()
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    fig.subplots_adjust(left=.115, right=.79, bottom=.14, top=.89)
    plot.plot_volcano(ax, table, annotate=False)
    ax.set_xlim(-.8, 1.4)
    ax.set_ylim(-1.5, 55)
    ax.set_xticks([-.5, 0, .5, 1])
    ax.set_yticks(np.arange(0, 51, 10))
    ax.set_title("Acquisition-mode differences in acoustic features", loc="left",
                 fontsize=8, fontweight="bold", pad=8)
    ax.set_xlabel("Rank-biserial effect size (solicited − longitudinal)", fontsize=7)
    ax.set_ylabel("−log10(BH-FDR q value)", fontsize=7)
    ax.grid(False)
    # Recreate the two reference lines with local gaps around annotation text.
    for line in list(ax.lines):
        x = np.asarray(line.get_xdata())
        if len(x) == 2 and np.all(x == x[0]) and abs(float(x[0])) == .5:
            line.remove()
    labels = plot._volcano_labels(table)
    annotations = []
    label_positions = {}
    for sign, positions in [(-1, [3.5, 7, 10.5, 15, 20]), (1, [39, 42.5, 46, 49.5, 53])]:
        selected = labels[np.sign(labels["effect_size"]) == sign].sort_values("neg_log10_fdr_q")
        assert len(selected) == len(positions)
        for (_, row), y in zip(selected.iterrows(), positions):
            x = -.75 if sign < 0 else .88
            annotation = ax.annotate(row["feature_label"],
                xy=(row["effect_size"], row["neg_log10_fdr_q"]), xytext=(x, y),
                ha="left", va="center", fontsize=6.2,
                arrowprops={"arrowstyle": "-", "linewidth": .45, "color": "#888888",
                            "shrinkA": 4, "shrinkB": 3}, zorder=5)
            annotations.append(annotation)
            label_positions[row["Feature"]] = [x, y]
    plot.add_category_legend(fig, (.815, .40), loc="center left", ncol=1)
    plot.add_panel_label(ax, "a")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Text.get_window_extent excludes the leader line, so only text interrupts the grid.
    from matplotlib.text import Text
    boxes = [Text.get_window_extent(text, renderer).padded(1.5).transformed(ax.transData.inverted())
             for text in annotations]
    for y in ax.get_yticks():
        blocked = [(b.x0, b.x1) for b in boxes if b.y0 <= y <= b.y1]
        for lo, hi in clear_intervals(-.8, 1.4, blocked):
            ax.plot([lo, hi], [y, y], color="#DEDEDE", linewidth=.5, zorder=0)
    for x in [-.5, .5, 1.0]:
        blocked = [(b.y0, b.y1) for b in boxes if b.x0 <= x <= b.x1]
        for lo, hi in clear_intervals(-1.5, 55, blocked):
            ax.plot([x, x], [lo, hi], color="#DEDEDE", linewidth=.5,
                    linestyle=":" if abs(x) == .5 else "-", zorder=0)
    points = np.concatenate([np.asarray(c.get_offsets()) for c in ax.collections])
    expected = table[["effect_size", "neg_log10_fdr_q"]].to_numpy()
    np.testing.assert_allclose(points[np.argsort(points[:, 0])],
                               expected[np.argsort(expected[:, 0])], rtol=0, atol=1e-12)
    assert len(points) == 92
    stem = args.output_dir / "solicited_vs_longitudinal_volcano_plot"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(stem.with_suffix("." + ext), dpi=600, bbox_inches="tight")
    plt.close(fig)
    after = {p.name: sha256(p) for p in paths}
    assert before == after
    report = {"statistics_unchanged": True, "sha256": before,
              "points_verified": len(points), "significant_features": significant_count,
              "figure_size_inches": [6.4, 4.7], "xlim": [-.8, 1.4], "ylim": [-1.5, 55],
              "label_positions": label_positions}
    (args.output_dir / "volcano_style_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: approved volcano rendered; 92 data points verified; statistics unchanged.")


if __name__ == "__main__":
    main()
