"""Build multi-way contacts from Pore-C fragment alignment tables."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .genome import AUTOSOMES, bin_index

Hyperedge = Tuple[str, Tuple[int, ...]]  # (chrom, sorted unique bins)


def _open(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def iter_fragment_rows(path: Path, min_mapq: int = 40) -> Iterable[Tuple[str, str, int]]:
    """Yield (read_key, chrom, start) for primary passing alignments."""
    with _open(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            chrom = row.get("chrom") or row.get("chr") or ""
            if chrom not in AUTOSOMES:
                continue
            if str(row.get("pass_filter", "True")).lower() not in {"true", "1", "t"}:
                continue
            align_type = str(row.get("align_type", "primary")).lower()
            if align_type not in {"primary", ""}:
                continue
            try:
                mapq = float(row.get("mapping_quality", 0) or 0)
            except ValueError:
                continue
            if mapq < min_mapq:
                continue
            try:
                start = int(float(row.get("start", row.get("fragment_start", 0))))
            except ValueError:
                continue
            read_key = row.get("read_name") or row.get("read_idx")
            if not read_key:
                continue
            yield str(read_key), chrom, start


def reads_to_hyperedges(
    rows: Iterable[Tuple[str, str, int]],
    resolution: int,
) -> List[Hyperedge]:
    """Group monomers by read and keep intra-chromosomal multi-way sets."""
    by_read: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for read_key, chrom, start in rows:
        by_read[read_key].append((chrom, bin_index(start, resolution)))

    edges: List[Hyperedge] = []
    for loci in by_read.values():
        by_chrom: Dict[str, Set[int]] = defaultdict(set)
        for chrom, bix in loci:
            by_chrom[chrom].add(bix)
        for chrom, bins in by_chrom.items():
            if len(bins) >= 2:
                edges.append((chrom, tuple(sorted(bins))))
    return edges


def pair_filter(
    edges: Sequence[Hyperedge],
    percentile: float = 85.0,
) -> List[Hyperedge]:
    """Dotson et al. 85th-percentile pairwise frequency filter, then regroup."""
    import numpy as np

    pair_counts: Dict[Tuple[str, int, int], int] = defaultdict(int)
    for chrom, bins in edges:
        for i, a in enumerate(bins):
            for b in bins[i + 1 :]:
                pair_counts[(chrom, a, b)] += 1
    if not pair_counts:
        return []
    threshold = float(np.percentile(list(pair_counts.values()), percentile))
    keep_pairs = {pair for pair, count in pair_counts.items() if count >= threshold}

    filtered: List[Hyperedge] = []
    for chrom, bins in edges:
        nodes: Set[int] = set()
        for i, a in enumerate(bins):
            for b in bins[i + 1 :]:
                if (chrom, a, b) in keep_pairs:
                    nodes.add(a)
                    nodes.add(b)
        if len(nodes) >= 2:
            filtered.append((chrom, tuple(sorted(nodes))))
    # unique hyperedges
    return sorted(set(filtered))


def load_hyperedges(path: Path, resolution: int, min_mapq: int, percentile: float) -> List[Hyperedge]:
    def _counted():
        n = 0
        for row in iter_fragment_rows(path, min_mapq=min_mapq):
            n += 1
            if n % 500000 == 0:
                print(f"    ... {n:,} passing monomers")
            yield row
        print(f"    ... {n:,} passing monomers total")

    raw = reads_to_hyperedges(_counted(), resolution)
    print(f"    raw multi-way/pairwise reads: {len(raw)}")
    kept = pair_filter(raw, percentile=percentile)
    print(f"    after {percentile}th-percentile pair filter: {len(kept)}")
    return kept
