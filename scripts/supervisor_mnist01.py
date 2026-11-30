"""The supervisor report's combined MNIST-on-grass 0/1 figure: every method in one place (it replaces the report's
earlier residual-graph figure and its appendix controls figure). Nothing is recomputed except the plot.

docs/supervisor_report/figures/mnist01_seed3.png, confirmation seed 3:
- rows 1-2: all eight maps colored by digit (0 blue, 1 orange), each titled with its seed-3 digit kNN accuracy and
  grass recall from its run record (cPCA-2D: results/cpca2d_posthoc/runs.csv);
- row 3: four of them colored by the mean brightness of each image's grass patch (one colorbar).
The cPCA-2D projection is drawn on the central 99% of points, as in the single-cell figures. Needs the embeddings and
data/processed/ (cluster).

    python scripts/supervisor_mnist01.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import mnist_grass as mg  # noqa: E402
from scripts.bsgraph_report import FIG_SEED, OUT as BSGRAPH, STORED, STORED_C  # noqa: E402

DOC = ROOT / "docs" / "supervisor_report"
DIGIT_COLORS = np.array(["#2a78d6", "#eb6834"])  # 0 blue, 1 orange, as in the fainter-digits figure
POSTHOC = ROOT / "results" / "cpca2d_posthoc" / "runs.csv"


def panels():
    """(title, embedding stem or None for cPCA-2D) in display order; BN = background negatives (the earlier
    background-contrastive term)."""
    rc = f"r_c_m{json.loads((BSGRAPH / 'selection.json').read_text())['best_m_B']}"
    stem = f"confirmation_seed{FIG_SEED}_"
    return [("BC-NE", BSGRAPH / "runs" / f"{stem}r_a"),
            ("BC-NE+BN", BSGRAPH / "runs" / f"{stem}{rc}"),
            ("raw graph+BN", STORED / "runs" / f"{stem}{STORED_C}"),
            ("plain Neg-t-SNE", STORED / "runs" / f"{stem}a"),
            ("t-SNE", STORED / "runs" / f"{stem}T1"),
            ("PCA-50 → t-SNE", STORED / "runs" / f"{stem}T2"),
            ("cPCA → t-SNE", STORED / "runs" / f"{stem}T3"),
            ("cPCA-2D*", None)]


GRASS_ROW = ("BC-NE", "raw graph+BN", "t-SNE", "cPCA → t-SNE")


def load(stem):
    if stem is not None:
        return np.load(f"{stem}.npy"), json.loads(Path(f"{stem}.json").read_text())
    with open(POSTHOC) as f:
        rec = next(r for r in csv.DictReader(f) if r["data"] == "0/1" and r["stage"] == "confirmation"
                   and int(r["seed"]) == FIG_SEED)
    with np.load(STORED / "runs" / f"confirmation_seed{FIG_SEED}_T3_cpca2d.npz") as f:
        e = f[f"{float(rec['alpha']):.6g}"]
    return e, {"digit_acc": float(rec["digit_acc"]), "recall_grass": float(rec["recall_grass"])}


def draw(ax, e, c, order, central, **kw):
    e = e[order]
    ax.scatter(*e.T, c=c[order], s=0.5, edgecolor="none", rasterized=True, **kw)
    if central:  # a linear projection: a few extreme points otherwise compress the bulk
        lo, hi = np.percentile(e, 0.5, axis=0), np.percentile(e, 99.5, axis=0)
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    else:
        ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")


def figure():
    d = mg.load(mg.processed_path(FIG_SEED, ROOT))
    y, brightness = d["y"], d["grass_T"].mean(axis=1)
    order = np.random.default_rng(0).permutation(len(y))
    loaded = {title: load(stem) for title, stem in panels()}
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm"}):
        fig, axes = plt.subplots(3, 4, figsize=(7.2, 6.0))
        for ax, (title, _) in zip(axes[:2].flat, panels()):
            e, rec = loaded[title]
            draw(ax, e, DIGIT_COLORS[y], order, central=title.endswith("*"))
            ax.set_title(f"{title}\nacc {rec['digit_acc']:.3f} · grass rec. {rec['recall_grass']:.3f}", fontsize=8)
        for ax, title in zip(axes[2], GRASS_ROW):
            draw(ax, loaded[title][0], brightness, order, central=False, cmap="viridis",
                 vmin=brightness.min(), vmax=brightness.max())
            ax.set_title(f"{title}\nby grass brightness", fontsize=8)
        handles = [plt.Line2D([], [], marker="o", ls="", ms=5, color=c, label=f"digit {k}")
                   for k, c in enumerate(DIGIT_COLORS)]
        fig.legend(handles=handles, frameon=False, loc="upper center", ncol=2, fontsize=8,
                   bbox_to_anchor=(0.5, 0.375))
        fig.tight_layout(h_pad=1.6, w_pad=0.4, rect=(0, 0, 0.93, 1))
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(brightness.min(), brightness.max()))
        pos = axes[2, 3].get_position()
        cax = fig.add_axes([0.935, pos.y0 + 0.01, 0.012, pos.height - 0.02])
        cb = fig.colorbar(sm, cax=cax)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("grass brightness", fontsize=7.5)
        fig.savefig(DOC / "figures" / f"mnist01_seed{FIG_SEED}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    figure()
