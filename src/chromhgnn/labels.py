"""Dotson-style transcription-cluster labels on observed hyperedges."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .hypergraph import ChromosomeHypergraph


def cluster_flags(
    graph: ChromosomeHypergraph,
    X: np.ndarray,
    feature_index: Dict[str, int],
) -> Dict[str, np.ndarray]:
    """Label each hyperedge as potential cluster / cluster / specialized.

    Feature columns are log1p counts, so we treat >0 as overlap.
    """
    atac = X[:, feature_index["atac"]]
    pol2 = X[:, feature_index["pol2"]]
    n_genes = X[:, feature_index["n_genes"]]
    n_tf = X[:, feature_index["n_tf"]]
    ctcf = X[:, feature_index["ctcf"]]
    rad21 = X[:, feature_index["rad21"]]
    smc3 = X[:, feature_index["smc3"]]

    m = len(graph.hyperedges)
    potential = np.zeros(m, dtype=bool)
    cluster = np.zeros(m, dtype=bool)
    specialized = np.zeros(m, dtype=bool)
    has_ctcf = np.zeros(m, dtype=bool)
    has_cohesin = np.zeros(m, dtype=bool)

    for j, nodes in enumerate(graph.hyperedges):
        idx = np.array(nodes, dtype=int)
        if idx.size == 0:
            continue
        all_open = np.all(atac[idx] > 0)
        any_pol2 = np.any(pol2[idx] > 0)
        genes = float(n_genes[idx].sum())
        tfs = float(n_tf[idx].sum())
        potential[j] = bool(all_open and any_pol2)
        cluster[j] = bool(potential[j] and genes >= 2)
        specialized[j] = bool(cluster[j] and tfs >= 1)
        has_ctcf[j] = bool(np.any(ctcf[idx] > 0))
        has_cohesin[j] = bool(np.any(rad21[idx] > 0) or np.any(smc3[idx] > 0))
    return {
        "potential": potential,
        "cluster": cluster,
        "specialized": specialized,
        "has_ctcf": has_ctcf,
        "has_cohesin": has_cohesin,
    }


FEATURE_INDEX = {
    "atac": 0,
    "pol2": 1,
    "ctcf": 2,
    "rad21": 3,
    "smc3": 4,
    "rna": 5,
    "n_genes": 6,
    "n_tf": 7,
}


def summarize_clusters(graphs: Dict[str, ChromosomeHypergraph], labels: Dict[str, dict]) -> dict:
    rows: List[dict] = []
    for chrom, graph in graphs.items():
        lab = labels[chrom]
        orders = np.array([len(e) for e in graph.hyperedges], dtype=int)
        rows.append(
            {
                "chrom": chrom,
                "n_contacts": int(len(graph.hyperedges)),
                "n_kge3": int((orders >= 3).sum()),
                "n_potential": int(lab["potential"].sum()),
                "n_cluster": int(lab["cluster"].sum()),
                "n_specialized": int(lab["specialized"].sum()),
            }
        )
    return {"per_chrom": rows}
