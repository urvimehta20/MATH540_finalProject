"""ENCODE peak and RNA-seq quantification loaders."""

from __future__ import annotations

import gzip
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .genome import AUTOSOMES, bin_index


def _open(path: Path):
    # ENCODE downloads may be gzip even without a .gz suffix.
    handle = open(path, "rb")
    magic = handle.read(2)
    handle.seek(0)
    if magic == b"\x1f\x8b":
        return gzip.GzipFile(fileobj=handle, mode="rb")
    return handle


def load_bed_intervals(path: Path) -> List[Tuple[str, int, int, float]]:
    intervals: List[Tuple[str, int, int, float]] = []
    raw = _open(path)
    with raw:
        for line in raw:
            if not line or line.startswith(b"#") or line.startswith(b"track"):
                continue
            try:
                text = line.decode("utf-8", errors="ignore")
            except Exception:
                continue
            parts = text.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[0]
            if chrom not in AUTOSOMES:
                continue
            try:
                start, end = int(parts[1]), int(parts[2])
            except ValueError:
                continue
            signal = 1.0
            if len(parts) > 6:
                try:
                    signal = float(parts[6])
                except ValueError:
                    signal = 1.0
            intervals.append((chrom, start, end, signal))
    return intervals


def bin_signal(
    intervals: Iterable[Tuple[str, int, int, float]],
    n_bins: Dict[str, int],
    resolution: int,
) -> Dict[str, List[float]]:
    out = {chrom: [0.0] * n for chrom, n in n_bins.items()}
    for chrom, start, end, signal in intervals:
        if chrom not in out:
            continue
        first = bin_index(start, resolution)
        last = bin_index(max(end - 1, start), resolution)
        for bix in range(first, last + 1):
            if 0 <= bix < len(out[chrom]):
                out[chrom][bix] += signal
    return out


def load_rna_tpm(path: Path) -> Dict[str, float]:
    import pandas as pd

    table = pd.read_csv(path, sep="\t")
    gene_col = "gene_id" if "gene_id" in table.columns else table.columns[0]
    tpm_col = "TPM" if "TPM" in table.columns else "tpm"
    tpm: Dict[str, float] = defaultdict(float)
    for gene_id, value in zip(table[gene_col], table[tpm_col]):
        key = str(gene_id).split(".")[0]
        try:
            tpm[key] += float(value)
        except (TypeError, ValueError):
            continue
    return dict(tpm)
