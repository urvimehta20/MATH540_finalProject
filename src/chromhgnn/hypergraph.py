"""Incidence-matrix hypergraphs, Laplacian, entropy, and similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .contacts import Hyperedge


@dataclass
class ChromosomeHypergraph:
    chrom: str
    n_nodes: int
    hyperedges: List[Tuple[int, ...]]  # sorted unique node tuples, order >= 2
    incidence: np.ndarray  # n x m float64 {0,1}

    @property
    def n_edges(self) -> int:
        return self.incidence.shape[1]


def edges_by_chrom(edges: Sequence[Hyperedge], n_bins: Dict[str, int]) -> Dict[str, List[Tuple[int, ...]]]:
    grouped: Dict[str, List[Tuple[int, ...]]] = {c: [] for c in n_bins}
    for chrom, bins in edges:
        if chrom not in grouped:
            continue
        clipped = tuple(b for b in bins if 0 <= b < n_bins[chrom])
        if len(clipped) >= 2:
            grouped[chrom].append(clipped)
    for chrom in grouped:
        grouped[chrom] = sorted(set(grouped[chrom]))
    return grouped


def incidence_from_edges(n_nodes: int, edges: Sequence[Tuple[int, ...]]) -> np.ndarray:
    if not edges:
        return np.zeros((n_nodes, 0), dtype=np.float64)
    H = np.zeros((n_nodes, len(edges)), dtype=np.float64)
    for j, nodes in enumerate(edges):
        for i in nodes:
            if 0 <= i < n_nodes:
                H[i, j] = 1.0
    return H


def build_chrom_hypergraphs(
    edges: Sequence[Hyperedge],
    n_bins: Dict[str, int],
    min_order: int = 2,
) -> Dict[str, ChromosomeHypergraph]:
    grouped = edges_by_chrom(edges, n_bins)
    graphs: Dict[str, ChromosomeHypergraph] = {}
    for chrom, chrom_edges in grouped.items():
        kept = [e for e in chrom_edges if len(e) >= min_order]
        H = incidence_from_edges(n_bins[chrom], kept)
        graphs[chrom] = ChromosomeHypergraph(chrom, n_bins[chrom], kept, H)
    return graphs


def hypergraph_laplacian(H: np.ndarray) -> np.ndarray:
    """L = D - H E^{-1} H^T from Dotson et al. Eq. (1)."""
    if H.size == 0 or H.shape[1] == 0:
        n = H.shape[0]
        return np.zeros((n, n), dtype=np.float64)
    Hf = np.clip(np.nan_to_num(np.asarray(H, dtype=np.float64), nan=0.0), 0.0, 1.0)
    node_deg = Hf.sum(axis=1)
    edge_ord = Hf.sum(axis=0)
    E_inv = np.diag(1.0 / np.maximum(edge_ord, 1.0))
    D = np.diag(node_deg)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        L = D - (Hf @ E_inv @ Hf.T)
    return np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)


def hypergraph_entropy(H: np.ndarray) -> float:
    """Von Neumann entropy of the hypergraph Laplacian (Dotson Eq. 2)."""
    L = hypergraph_laplacian(H)
    eigvals = np.linalg.eigvalsh(L)
    eigvals = np.clip(eigvals, 0.0, None)
    total = eigvals.sum()
    if total <= 0:
        return 0.0
    p = eigvals / total
    p = p[p > 1e-12]
    return float(-np.sum(p * np.log(p)))


def spectral_features(H: np.ndarray, k: int = 8) -> np.ndarray:
    """Fiedler-style skip features: smallest k Laplacian eigenvectors + SVD of H."""
    n = H.shape[0]
    k = min(k, max(n - 1, 1))
    L = hypergraph_laplacian(H)
    evals, evecs = np.linalg.eigh(L)
    # skip the trivial (near-zero) eigenvector when possible
    start = 1 if n > 2 else 0
    lap = evecs[:, start : start + k]
    if lap.shape[1] < k:
        lap = np.pad(lap, ((0, 0), (0, k - lap.shape[1])))
    if H.shape[1] >= 1:
        u, s, _ = np.linalg.svd(H, full_matrices=False)
        n_s = min(k, u.shape[1])
        svd = u[:, :n_s] * s[:n_s]
        if svd.shape[1] < k:
            svd = np.pad(svd, ((0, 0), (0, k - svd.shape[1])))
    else:
        svd = np.zeros((n, k))
    signs = np.sign(lap[0] + 1e-8)
    lap = lap * signs
    return np.concatenate([lap, svd], axis=1).astype(np.float32)


def clique_adjacency(H: np.ndarray) -> np.ndarray:
    if H.shape[1] == 0:
        return np.zeros((H.shape[0], H.shape[0]), dtype=np.float64)
    Hf = np.clip(np.nan_to_num(H, nan=0.0), 0.0, 1.0).astype(np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        A = Hf @ Hf.T
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(A, 0.0)
    return (A > 0.5).astype(np.float64)


def hypergraph_similarity(H_a: np.ndarray, H_b: np.ndarray, k: int = 8) -> float:
    """Subspace (projection) similarity of leading incidence singular vectors.

    This is a practical Surana–Chen–Rajapakse-style spectral HSM: 1 minus the
    normalized Frobenius distance between rank-k projectors of H.
    """
    k = max(1, k)

    def projector(H: np.ndarray) -> np.ndarray:
        n = H.shape[0]
        if H.shape[1] == 0:
            return np.zeros((n, n))
        u, s, _ = np.linalg.svd(H, full_matrices=False)
        rank = min(k, int((s > 1e-8).sum()) or 1)
        u_k = u[:, :rank]
        return u_k @ u_k.T

    pa, pb = projector(H_a), projector(H_b)
    dist = np.linalg.norm(pa - pb, ord="fro")
    denom = np.sqrt(pa.shape[0] * 2.0)
    return float(max(0.0, 1.0 - dist / max(denom, 1e-8)))


def order_histogram(edges: Sequence[Tuple[int, ...]], max_order: int = 8) -> np.ndarray:
    hist = np.zeros(max_order + 1, dtype=int)
    for e in edges:
        k = min(len(e), max_order)
        hist[k] += 1
    return hist
