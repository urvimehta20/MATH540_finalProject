"""Chromosome sizes, bins, and a compact human TF list."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]

# Human TFs used for specialized transcription-cluster labels.
# Core set from Dotson et al. examples plus Lambert et al. sequence-specific TFs.
HUMAN_TFS = {
    "ATF5", "BACH1", "CLOCK", "CTCF", "DNMT1", "E2F1", "EGR1", "EGR2", "ELF1",
    "ETS2", "ETV2", "FOS", "FOXO3", "GLIS3", "HBP1", "HES1", "HES4", "HINFP",
    "HIVEP1", "HOXB6", "IRF1", "IRF7", "IRF8", "KLF10", "KLF13", "LHX9", "LIN54",
    "MAFK", "MBD2", "MEF2C", "MITF", "MYC", "NFKB1", "NFIX", "NFYA", "NRF1",
    "PRRX1", "RARB", "RFX5", "RFX7", "SMAD1", "SMAD4", "SOX11", "SP1", "STAT3",
    "STAT4", "STAT6", "TCF4", "TCFL5", "TEF", "TET1", "TFEC", "TGIF1", "YY1",
    "ZKSCAN1", "ZNF282", "ZNF320", "ZNF398", "ZNF667", "CEBPB", "JUN", "MAX",
    "REST", "GATA1", "GATA2", "GATA3", "PAX5", "EBF1", "SPI1", "RUNX1", "IKZF1",
    "BCL11A", "BCL6", "POU2F2", "FOXP1", "TBX21", "RORA", "ESR1", "AR", "TP53",
}


def load_chrom_sizes(path: Path) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    with open(path) as handle:
        for line in handle:
            chrom, size = line.rstrip().split()[:2]
            sizes[chrom] = int(size)
    return sizes


def n_bins(chrom_size: int, resolution: int) -> int:
    return (chrom_size + resolution - 1) // resolution


def bin_index(start: int, resolution: int) -> int:
    return int(start) // resolution


def bin_interval(chrom: str, idx: int, resolution: int, chrom_size: int) -> Tuple[str, int, int]:
    start = idx * resolution
    end = min(start + resolution, chrom_size)
    return chrom, start, end


def autosome_bins(chrom_sizes: Dict[str, int], resolution: int) -> Dict[str, int]:
    return {c: n_bins(chrom_sizes[c], resolution) for c in AUTOSOMES if c in chrom_sizes}


def parse_gencode_tss(gtf_path: Path) -> List[dict]:
    """Return protein-coding gene TSS records."""
    import gzip

    genes: List[dict] = []
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = {}
            for field in parts[8].split(";"):
                field = field.strip()
                if not field:
                    continue
                if " " not in field:
                    continue
                key, val = field.split(" ", 1)
                attrs[key] = val.strip().strip('"')
            if attrs.get("gene_type") not in {"protein_coding", "protein_coding_LoF"}:
                # GENCODE v43 uses gene_type
                if attrs.get("gene_biotype") != "protein_coding":
                    continue
            chrom = parts[0]
            if chrom not in AUTOSOMES:
                continue
            start, end, strand = int(parts[3]) - 1, int(parts[4]), parts[6]
            tss = start if strand == "+" else end
            gene_id = attrs.get("gene_id", "").split(".")[0]
            genes.append(
                {
                    "chrom": chrom,
                    "tss": tss,
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "gene_id": gene_id,
                    "gene_name": attrs.get("gene_name", gene_id),
                    "is_tf": attrs.get("gene_name", "") in HUMAN_TFS,
                }
            )
    return genes
