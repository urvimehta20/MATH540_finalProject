"""Hard negative sampling for k-way chromatin hyperedge prediction."""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .hypergraph import ChromosomeHypergraph, clique_adjacency


def _span(nodes: Sequence[int]) -> int:
    return int(max(nodes) - min(nodes))


def sample_random(n_nodes: int, k: int, forbidden: Set[Tuple[int, ...]], rng: np.random.Generator) -> Tuple[int, ...]:
    for _ in range(200):
        nodes = tuple(sorted(rng.choice(n_nodes, size=k, replace=False).tolist()))
        if nodes not in forbidden:
            return nodes
    return tuple(sorted(rng.choice(n_nodes, size=k, replace=False).tolist()))


def sample_distance_matched(
    n_nodes: int,
    k: int,
    target_span: int,
    forbidden: Set[Tuple[int, ...]],
    rng: np.random.Generator,
) -> Tuple[int, ...]:
    lo = max(1, int(0.8 * target_span))
    hi = max(lo + 1, int(1.2 * target_span + 1))
    for _ in range(300):
        span = int(rng.integers(lo, hi + 1))
        start_max = n_nodes - span - 1
        if start_max <= 0:
            break
        start = int(rng.integers(0, start_max + 1))
        end = start + span
        if k == 2:
            cand = (start, end)
        else:
            mid = rng.choice(np.arange(start + 1, end), size=k - 2, replace=False) if end - start - 1 >= k - 2 else []
            cand = tuple(sorted([start, end, *map(int, mid)]))
        if len(set(cand)) == k and cand not in forbidden and all(0 <= x < n_nodes for x in cand):
            return cand
    return sample_random(n_nodes, k, forbidden, rng)


def sample_pairwise_not_multiway(
    clique_nodes: List[Tuple[int, ...]],
    forbidden: Set[Tuple[int, ...]],
    rng: np.random.Generator,
    n_nodes: int,
    k: int,
) -> Tuple[int, ...]:
    if clique_nodes:
        for _ in range(100):
            cand = clique_nodes[int(rng.integers(0, len(clique_nodes)))]
            if cand not in forbidden:
                return cand
    return sample_random(n_nodes, k, forbidden, rng)


def enumerate_pairwise_cliques(A: np.ndarray, k: int, limit: int = 5000) -> List[Tuple[int, ...]]:
    """Greedy sample of k-sets whose every pair is an edge in the clique expansion."""
    n = A.shape[0]
    neighbors = [np.flatnonzero(A[i] > 0) for i in range(n)]
    found: List[Tuple[int, ...]] = []
    rng = np.random.default_rng(540 + k)
    tries = 0
    while len(found) < limit and tries < limit * 20:
        tries += 1
        i = int(rng.integers(0, n))
        nbrs = neighbors[i]
        if len(nbrs) < k - 1:
            continue
        pick = rng.choice(nbrs, size=k - 1, replace=False)
        nodes = tuple(sorted([i, *map(int, pick)]))
        ok = True
        for a_i, a in enumerate(nodes):
            for b in nodes[a_i + 1 :]:
                if A[a, b] <= 0:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            found.append(nodes)
    return found


def build_examples(
    graph: ChromosomeHypergraph,
    min_order: int,
    max_order: int,
    per_positive: int,
    seed: int,
) -> Dict[str, dict]:
    """Return positives and three negative classes for each order k."""
    rng = np.random.default_rng(seed)
    A = clique_adjacency(graph.incidence)
    forbidden = {tuple(e) for e in graph.hyperedges}
    by_k: Dict[int, dict] = {}
    cliques = {k: enumerate_pairwise_cliques(A, k) for k in range(min_order, max_order + 1)}
    for k in range(min_order, max_order + 1):
        pos = [e for e in graph.hyperedges if len(e) == k]
        negs = {"random": [], "distance": [], "pairwise": []}
        for e in pos:
            for _ in range(per_positive):
                negs["random"].append(sample_random(graph.n_nodes, k, forbidden, rng))
                negs["distance"].append(
                    sample_distance_matched(graph.n_nodes, k, _span(e), forbidden, rng)
                )
                negs["pairwise"].append(
                    sample_pairwise_not_multiway(cliques[k], forbidden, rng, graph.n_nodes, k)
                )
                forbidden.add(negs["random"][-1])
                forbidden.add(negs["distance"][-1])
                forbidden.add(negs["pairwise"][-1])
        by_k[k] = {"pos": pos, "neg": negs}
    return by_k
