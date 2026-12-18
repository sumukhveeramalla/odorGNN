"""Figures from the CSV/NPZ outputs of run_benchmark.py, run_chirality.py and run_analysis.py.

Example:
    python scripts/make_figures.py --bench results/benchmark \
        --chirality results/chirality --analysis results/analysis_gps --out results/figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAMES = {"rf": "Random forest\n(Morgan)", "fp_mlp": "MLP\n(Morgan)", "gcn": "GCN", "gps": "Graph\ntransformer"}
COLORS = {"rf": "#9AA5B1", "fp_mlp": "#7B8794", "gcn": "#3E7CB1", "gps": "#C2410C"}
FAMILIES = ["fruity", "woody", "floral", "sulfurous", "musk", "citrus", "mint", "green"]
FAM_COLORS = ["#E69F00", "#8C564B", "#CC79A7", "#B8A000", "#56B4E9", "#D55E00", "#009E73", "#4D4D4D"]
FAM_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def jitter_points(ax, x, vals, color, rng, size=22):
    ax.scatter(x + rng.uniform(-0.08, 0.08, len(vals)), vals, s=size, color=color, edgecolor="white",
               linewidth=0.5, zorder=3)
    ax.hlines(np.mean(vals), x - 0.25, x + 0.25, color="black", linewidth=1.4, zorder=4)


def fig_benchmark(runs, out):
    order = [m for m in ["rf", "fp_mlp", "gcn", "gps"] if m in set(runs.model)]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, metric, ylab in [(axes[0], "test_auroc", "Mean test AUROC"), (axes[1], "test_macro_f1", "Macro-F1 (test)")]:
        for i, m in enumerate(order):
            jitter_points(ax, i, runs[runs.model == m][metric].values, COLORS[m], rng)
        ax.set_xticks(range(len(order)), [NAMES[m] for m in order])
        ax.set_ylabel(ylab)
        ax.margins(x=0.08, y=0.15)
    axes[0].set_title("Fingerprints vs. graph models, scaffold split")
    fig.tight_layout()
    fig.savefig(out)
    return fig


def fig_per_label(summ, out, model="gps", n_show=12):
    s = summ[summ.model == model].dropna(subset=["mean"]).sort_values("mean")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    show = pd.concat([s.head(n_show), s.tail(n_show)])
    y = np.arange(len(show))
    cols = ["#7B8794"] * n_show + [COLORS[model]] * n_show
    axes[0].hlines(y, 0.5, show["mean"], color="#C8CDD2", linewidth=1)
    axes[0].scatter(show["mean"], y, color=cols, s=18, zorder=3)
    axes[0].set_yticks(y, show.label)
    axes[0].axvline(0.5, color="#6B6B6B", linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("Test AUROC (mean of 3 splits)")
    axes[0].set_title(f"Hardest and easiest {n_show} labels")
    axes[1].scatter(s.prevalence * 100, s["mean"], s=12, color=COLORS[model], alpha=0.7, edgecolor="none")
    axes[1].set_xscale("log")
    axes[1].set_xticks([1, 3, 10, 30], ["1%", "3%", "10%", "30%"])
    axes[1].set_xlabel("Label prevalence in dataset")
    axes[1].set_ylabel("Test AUROC")
    rho = s[["prevalence", "mean"]].corr(method="spearman").iloc[0, 1]
    axes[1].set_title(f"Learnability vs. frequency (Spearman ρ = {rho:.2f})")
    fig.tight_layout()
    fig.savefig(out)
    return fig, rho


def fig_umap(emb_npz, out, seed=0):
    import umap
    d = np.load(emb_npz, allow_pickle=True)
    Z, Y, labels = d["z"], d["Y"], list(d["labels"])
    xy = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(Z)
    fams = [f for f in FAMILIES if f in labels]
    F = np.stack([Y[:, labels.index(f)] for f in fams], 1)
    single = F.sum(1) == 1
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.scatter(xy[~single, 0], xy[~single, 1], s=2, color="#D9DDE1", edgecolor="none", rasterized=True)
    for k, f in enumerate(fams):
        m = single & (F[:, k] == 1)
        ax.scatter(xy[m, 0], xy[m, 1], s=6, color=FAM_COLORS[k], marker=FAM_MARKERS[k], edgecolor="none",
                   label=f"{f} (n={m.sum()})", rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.annotate("", xy=(0.12, 0.0), xytext=(0, 0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(0.0, 0.12), xytext=(0, 0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(0.13, 0.0, "UMAP 1", transform=ax.transAxes, va="center", fontsize=7)
    ax.text(0.0, 0.13, "UMAP 2", transform=ax.transAxes, ha="center", fontsize=7, rotation=90)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2.5, handletextpad=0.3)
    ax.set_title("Odor map: molecules with one family label")
    fig.savefig(out)
    return fig, xy


def fig_chirality(ch, out):
    order = [m for m in ["gcn_2d", "gcn_cip", "gps_2d", "gps_cip"] if m in set(ch.model)]
    names = {"gcn_2d": "GCN\n2D", "gcn_cip": "GCN\n+ R/S labels", "gps_2d": "Graph transformer\n2D",
             "gps_cip": "Graph transformer\n+ R/S labels"}
    cols = {"gcn_2d": "#9DBBD8", "gcn_cip": COLORS["gcn"], "gps_2d": "#E8A784", "gps_cip": COLORS["gps"]}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for i, m in enumerate(order):
        jitter_points(ax, i, ch[ch.model == m].pair_rank_acc.values, cols[m], rng)
    ax.axhline(0.5, color="#6B6B6B", linewidth=0.8, linestyle=":")
    ax.text(len(order) - 0.5, 0.5, "chance / tie", va="bottom", ha="right", fontsize=7, color="#6B6B6B")
    ax.set_xticks(range(len(order)), [names[m] for m in order])
    ax.set_ylabel("Enantiomer ranking accuracy")
    ax.set_title("Which mirror image carries the label?")
    ax.margins(x=0.1, y=0.2)
    fig.tight_layout()
    fig.savefig(out)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench"); p.add_argument("--chirality"); p.add_argument("--analysis")
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.bench:
        fig_benchmark(pd.read_csv(f"{a.bench}/runs.csv"), f"{a.out}/benchmark.png")
    if a.analysis:
        summ = pd.read_csv(f"{a.analysis}/per_label_summary.csv")
        gnn = summ[summ.model.isin(["gcn", "gps"])].groupby("label").agg(mean=("mean", "mean"), prevalence=("prevalence", "first")).reset_index()
        fig_per_label(gnn.assign(model="gps"), f"{a.out}/per_label.png")
        fig_umap(f"{a.analysis}/embedding_all.npz", f"{a.out}/umap.png")
    if a.chirality:
        fig_chirality(pd.read_csv(f"{a.chirality}/chirality_runs.csv"), f"{a.out}/chirality.png")
