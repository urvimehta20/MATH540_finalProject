#!/usr/bin/env python3
"""Download GEO Pore-C fragment alignments, ENCODE tracks, and GENCODE annotations."""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

GEO_FILES = {
    "geo/GM12878_NlaIII_fragment_alignments.csv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4490nnn/GSM4490689/suppl/"
        "GSM4490689_GM12878_NlaIII_03044_GRCh38_bwa_0.7.17_sensitive_GIABhiconf_"
        "whatshap_0.19.c01520_default.fragment_alignments.csv.gz"
    ),
    "geo/GM12878_HindIII_fragment_alignments.csv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4490nnn/GSM4490689/suppl/"
        "GSM4490689_GM12878_HindIII_278f2_GRCh38_bwa_0.7.17_sensitive_GIABhiconf_"
        "whatshap_0.19.c01520_default.fragment_alignments.csv.gz"
    ),
    "geo/GSE211897_RAW.tar": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211897/suppl/GSE211897_RAW.tar"
    ),
}

ENCODE_BED = [
    "ENCFF410XEP",  # GM12878 ATAC
    "ENCFF912DZY",  # GM12878 Pol II
    "ENCFF951PEM",  # GM12878 CTCF
    "ENCFF310UDS",  # IMR-90 ATAC/DNase
    "ENCFF676DGR",  # IMR-90 Pol II
    "ENCFF203SRF",  # IMR-90 CTCF
    "ENCFF518RUC",  # BJ CTCF
]
ENCODE_TSV = ["ENCFF306TLL", "ENCFF418FIT", "ENCFF353SBP", "ENCFF496RIW", "ENCFF477JDG"]
ENCODE_COHESIN = ["ENCFF834GOT", "ENCFF082QDR", "ENCFF699YDJ", "ENCFF770ISZ"]

ANNOTATION = {
    "annotation/hg38.chrom.sizes": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
    "annotation/gencode.v43.basic.annotation.gtf.gz": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_43/"
        "gencode.v43.basic.annotation.gtf.gz"
    ),
}


def fetch(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"skip {dest}")
        return
    print(f"get  {dest.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "MATH540-chromhgnn"})
    with urllib.request.urlopen(req) as src, open(dest, "wb") as out:
        out.write(src.read())


def main():
    for rel, url in {**GEO_FILES, **ANNOTATION}.items():
        fetch(url, RAW / rel)
    for acc in ENCODE_BED:
        fetch(
            f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz",
            RAW / "encode" / f"{acc}.dat",
        )
    for acc in ENCODE_TSV:
        fetch(
            f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.tsv",
            RAW / "encode" / f"{acc}.tsv",
        )
    for acc in ENCODE_COHESIN:
        fetch(
            f"https://www.encodeproject.org/files/{acc}/@@download/{acc}.bed.gz",
            RAW / "encode" / f"{acc}.bed.gz",
        )
    print("done")


if __name__ == "__main__":
    main()
