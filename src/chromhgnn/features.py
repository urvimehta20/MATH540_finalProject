"""Node features: ENCODE tracks, expression, compartment PC1, coordinates."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .encode_tracks import bin_signal, load_bed_intervals, load_rna_tpm
from .genome import bin_index
from .hypergraph import ChromosomeHypergraph, clique_adjacency


TRACK_ORDER = ("atac", "pol2", "ctcf", "rad21", "smc3")


def gene_bin_expression(
    genes: Sequence[dict],
    tpm: Dict[str, float],
    n_bins: Dict[str, int],
    resolution: int,
    tpm_threshold: float,
) -> Dict[str, np.ndarray]:
    expr = {c: np.zeros(n, dtype=np.float32) for c, n in n_bins.items()}
    n_genes = {c: np.zeros(n, dtype=np.float32) for c, n in n_bins.items()}
    n_tf = {c: np.zeros(n, dtype=np.float32) for c, n in n_bins.items()}
    for gene in genes:
        chrom = gene["chrom"]
        if chrom not in expr:
            continue
        bix = bin_index(gene["tss"], resolution)
        if not (0 <= bix < len(expr[chrom])):
            continue
        value = float(tpm.get(gene["gene_id"], 0.0))
        expr[chrom][bix] += value
        if value >= tpm_threshold:
            n_genes[chrom][bix] += 1.0
            if gene.get("is_tf"):
                n_tf[chrom][bix] += 1.0
    return {"rna": expr, "n_genes": n_genes, "n_tf": n_tf}


def compartment_pc1_from_incidence(H: np.ndarray) -> np.ndarray:
    """Leading eigenvector of the clique expansion of H (compartment-like PC1)."""
    n = H.shape[0]
    A = clique_adjacency(H)
    if A.sum() == 0:
        return np.zeros(n, dtype=np.float32)
    deg = A.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    P = A / deg
    P = 0.5 * (P + P.T)
    _evals, evecs = np.linalg.eigh(P)
    v = evecs[:, -1]
    if v.sum() < 0:
        v = -v
    return v.astype(np.float32)


def compartment_pc1(graph: ChromosomeHypergraph) -> np.ndarray:
    return compartment_pc1_from_incidence(graph.incidence)


def assemble_node_features(
    graph: ChromosomeHypergraph,
    track_bins: Dict[str, Dict[str, List[float]]],
    gene_bins: Dict[str, Dict[str, np.ndarray]],
) -> np.ndarray:
    chrom = graph.chrom
    n = graph.n_nodes
    cols = []
    for name in TRACK_ORDER:
        vec = np.array(track_bins.get(name, {}).get(chrom, np.zeros(n)), dtype=np.float32)
        if vec.shape[0] != n:
            padded = np.zeros(n, dtype=np.float32)
            padded[: min(n, vec.shape[0])] = vec[: min(n, vec.shape[0])]
            vec = padded
        cols.append(np.log1p(np.maximum(vec, 0.0)))
    for name in ("rna", "n_genes", "n_tf"):
        vec = gene_bins[name][chrom]
        cols.append(np.log1p(np.maximum(vec, 0.0)))
    coord = np.linspace(0.0, 1.0, n, dtype=np.float32)
    cols.append(coord)
    cols.append(compartment_pc1(graph))
    X = np.stack(cols, axis=1)
    # z-score columns that are not already coordinates
    for j in range(X.shape[1] - 2):
        std = X[:, j].std()
        if std > 1e-6:
            X[:, j] = (X[:, j] - X[:, j].mean()) / std
    return X.astype(np.float32)


def load_all_tracks(paths: Dict[str, str], n_bins: Dict[str, int], resolution: int):
    tracks = {}
    for name, path in paths.items():
        tracks[name] = bin_signal(load_bed_intervals(path), n_bins, resolution)
    return tracks
