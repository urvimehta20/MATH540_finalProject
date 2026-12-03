"""Dotson-style figures for the course report."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def incidence_plot(H, chrom, out):
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    # show a subset of hyperedges for readability
    m = min(H.shape[1], 80)
    orders = H[:, :m].sum(0)
    order = np.argsort(-orders)
    vis = H[:, order]
    for j in range(vis.shape[1]):
        nodes = np.flatnonzero(vis[:, j])
        ax.plot([j, j], [nodes.min(), nodes.max()], color="0.85", lw=0.8, zorder=0)
        ax.scatter(np.full(len(nodes), j), nodes, s=12, c="#1f4e79", zorder=1)
    ax.set_xlabel("Hyperedges (sorted by order)")
    ax.set_ylabel(f"{chrom} 1 Mb bins")
    ax.set_title(f"Incidence visualization of {chrom} multi-way contacts")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def order_hist_plot(hist, chrom, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ks = np.arange(2, min(len(hist), 8))
    colors = ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b", "#b279a2"]
    ax.bar(ks, hist[ks], color=colors[: len(ks)], edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Contact order k")
    ax.set_ylabel("Number of unique hyperedges")
    ax.set_title(f"{chrom} contact-order histogram (1 Mb)")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def roc_plot(curves, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    colors = {"hgnn": "#1f4e79", "gcn": "#e45756", "svd": "#54a24b"}
    labels = {"hgnn": "Spectral HGNN", "gcn": "Clique-expansion GCN", "svd": "HAT / SVD logistic"}
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], color=colors.get(name, "gray"), lw=2, label=labels.get(name, name))
    ax.plot([0, 1], [0, 1], ls="--", c="0.6", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("chr-held-out ROC (distance-matched negatives)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def aupr_by_k(metrics, out):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    models = ["hgnn", "gcn", "svd"]
    labels = ["Spectral HGNN", "Clique GCN", "SVD logistic"]
    ks = ["3", "4", "5"]
    width = 0.24
    x = np.arange(len(ks))
    colors = ["#1f4e79", "#e45756", "#54a24b"]
    for i, (m, lab) in enumerate(zip(models, labels)):
        vals = [metrics["test"].get(m, {}).get("by_k", {}).get(k, {}).get("aupr", np.nan) for k in ks]
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=colors[i], edgecolor="black", lw=0.3)
    ax.set_xticks(x, [f"{k}-way" for k in ks])
    ax.set_ylabel("AUPR")
    ax.set_title("Held-out chromosomes: AUPR by contact order")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def hardneg_plot(metrics, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    models = ["hgnn", "gcn", "svd"]
    neg = ["random", "distance", "pairwise"]
    x = np.arange(len(neg))
    width = 0.24
    colors = ["#1f4e79", "#e45756", "#54a24b"]
    labels = ["Spectral HGNN", "Clique GCN", "SVD logistic"]
    for i, (m, lab) in enumerate(zip(models, labels)):
        vals = [metrics["test"].get(m, {}).get(t, {}).get("auc", np.nan) for t in neg]
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=colors[i], edgecolor="black", lw=0.3)
    ax.set_xticks(x, ["Random", "Distance-matched", "Pairwise ≠ multi-way"])
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Why easy negatives inflate performance")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def entropy_plot(metrics, out):
    spec = metrics.get("spectral", {})
    chroms = list(spec.keys())
    if not chroms:
        return
    series = [
        ("observed_entropy", "Observed", "#1f4e79", None),
        ("support_entropy", "Support only", "#9ecae1", None),
        ("hgnn", "HGNN", "#f58518", "entropy"),
        ("gcn", "GCN", "#e45756", "entropy"),
        ("svd", "SVD logistic", "#54a24b", "entropy"),
        ("random", "Random matched", "#b279a2", "entropy"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(chroms))
    width = 0.13
    offset = (len(series) - 1) / 2.0
    for i, (key, lab, color, inner) in enumerate(series):
        if inner is None:
            vals = [spec[c].get(key, np.nan) for c in chroms]
        else:
            vals = [spec[c].get(key, {}).get(inner, np.nan) for c in chroms]
        ax.bar(x + (i - offset) * width, vals, width, label=lab, color=color, edgecolor="black", lw=0.3)
    ax.set_xticks(x, chroms)
    ax.set_ylabel("Hypergraph entropy S(H)")
    ax.set_title("Entropy needs a reference: observed, support, models, random")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def cluster_ablation_plot(metrics, out):
    names = [
        ("hgnn", "HGNN"),
        ("gcn", "GCN"),
        ("svd", "SVD"),
        ("hgnn_noleak", "HGNN trained\nwithout Pol II/RNA"),
        ("hgnn_zero_leak_at_eval", "HGNN, Pol II/RNA\nzeroed at eval"),
        ("hgnn_zero_spec_at_eval", "HGNN, spectral\nfeatures zeroed"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(names))
    val = [metrics.get("val", {}).get(k, {}).get("cluster", {}).get("auc", np.nan) for k, _ in names]
    test = [metrics.get("test", {}).get(k, {}).get("cluster", {}).get("auc", np.nan) for k, _ in names]
    ax.bar(x - 0.18, val, 0.36, label="Validation (chr19–20)", color="#1f4e79", edgecolor="black", lw=0.3)
    ax.bar(x + 0.18, test, 0.36, label="Test (chr21–22)", color="#f58518", edgecolor="black", lw=0.3)
    ax.set_xticks(x, [lab for _, lab in names], fontsize=8)
    ax.set_ylabel("Cluster AUC")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Cluster head: does the model just read Pol II / RNA back?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def activity_enrichment(gm):
    """Mean z-scored ATAC / Pol II / RNA in bins that sit in a transcription cluster."""
    names = ["ATAC", "Pol II", "RNA"]
    idx = [0, 1, 5]
    acc = {n: {"cluster": [], "other": []} for n in names}
    for chrom, rec in gm["chroms"].items():
        X = rec["X"]
        cluster_nodes = set()
        for e, flag in zip(rec["hyperedges"], rec["labels"]["cluster"]):
            if flag:
                cluster_nodes.update(e)
        if not cluster_nodes:
            continue
        mask = np.zeros(X.shape[0], dtype=bool)
        mask[list(cluster_nodes)] = True
        for n, j in zip(names, idx):
            acc[n]["cluster"].append(float(X[mask, j].mean()))
            acc[n]["other"].append(float(X[~mask, j].mean()))
    return {n: {"cluster": float(np.mean(v["cluster"])), "other": float(np.mean(v["other"]))} for n, v in acc.items()}


def enrichment_plot(gm, out):
    stats = activity_enrichment(gm)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    names = list(stats)
    x = np.arange(len(names))
    ax.bar(x - 0.18, [stats[n]["cluster"] for n in names], 0.36, label="Bins in transcription clusters", color="#1f4e79", edgecolor="black", lw=0.3)
    ax.bar(x + 0.18, [stats[n]["other"] for n in names], 0.36, label="Other 1 Mb bins", color="#d4d4d4", edgecolor="black", lw=0.3)
    ax.axhline(0.0, ls="--", c="0.5", lw=1)
    ax.set_xticks(x, names)
    ax.set_ylabel("Mean z-scored signal")
    ax.set_title("Transcription-cluster bins are more accessible and transcribed")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return stats


def loss_plot(metrics, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(metrics["history"]["hgnn"], label="Spectral HGNN", color="#1f4e79")
    ax.plot(metrics["history"]["gcn"], label="Clique GCN", color="#e45756")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    _style()
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    fig_dir = ROOT / cfg["paths"]["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    with open(ROOT / "results" / "curves.pkl", "rb") as handle:
        curves_blob = pickle.load(handle)
    with open(ROOT / cfg["paths"]["processed"] / "GM12878_NlaIII__GM12878.pkl", "rb") as handle:
        gm = pickle.load(handle)

    chr22 = gm["chroms"]["chr22"]
    incidence_plot(chr22["incidence"], "chr22", fig_dir / "fig_incidence_chr22.png")
    order_hist_plot(chr22["order_hist"], "chr22", fig_dir / "fig_order_hist_chr22.png")
    roc_plot(curves_blob.get("test_curves", {}), fig_dir / "fig_roc_distance.png")
    aupr_by_k(metrics, fig_dir / "fig_aupr_by_k.png")
    hardneg_plot(metrics, fig_dir / "fig_hard_negatives.png")
    entropy_plot(metrics, fig_dir / "fig_entropy.png")
    cluster_ablation_plot(metrics, fig_dir / "fig_cluster_ablation.png")
    act = enrichment_plot(gm, fig_dir / "fig_enrichment.png")
    (ROOT / "results" / "activity_enrichment.json").write_text(json.dumps(act, indent=2))
    loss_plot(metrics, fig_dir / "fig_loss.png")
    print("[figures] wrote", fig_dir)


if __name__ == "__main__":
    main()
