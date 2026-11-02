"""Build processed hypergraphs, node features, and transcription-cluster labels."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

from .contacts import load_hyperedges
from .encode_tracks import load_rna_tpm
from .features import assemble_node_features, gene_bin_expression, load_all_tracks
from .genome import autosome_bins, load_chrom_sizes, parse_gencode_tss
from .hypergraph import build_chrom_hypergraphs, hypergraph_entropy, order_histogram
from .labels import FEATURE_INDEX, cluster_flags, summarize_clusters

ROOT = Path(__file__).resolve().parents[2]


def encode_paths(raw: Path, cell: str) -> Dict[str, Path]:
    if cell == "GM12878":
        return {
            "atac": raw / "encode" / "ENCFF410XEP.dat",
            "pol2": raw / "encode" / "ENCFF912DZY.dat",
            "ctcf": raw / "encode" / "ENCFF951PEM.dat",
            "rad21": raw / "encode" / "ENCFF834GOT.bed.gz",
            "smc3": raw / "encode" / "ENCFF082QDR.bed.gz",
        }
    if cell == "IMR90":
        return {
            "atac": raw / "encode" / "ENCFF310UDS.dat",
            "pol2": raw / "encode" / "ENCFF676DGR.dat",
            "ctcf": raw / "encode" / "ENCFF203SRF.dat",
            "rad21": raw / "encode" / "ENCFF699YDJ.bed.gz",
            "smc3": raw / "encode" / "ENCFF770ISZ.bed.gz",
        }
    raise KeyError(cell)


def rna_paths(raw: Path, cell: str):
    if cell == "GM12878":
        return [raw / "encode" / "ENCFF306TLL.tsv", raw / "encode" / "ENCFF418FIT.tsv"]
    if cell == "IMR90":
        return [raw / "encode" / "ENCFF353SBP.tsv", raw / "encode" / "ENCFF496RIW.tsv"]
    raise KeyError(cell)


def average_tpm(paths):
    acc: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for path in paths:
        if not path.exists():
            continue
        tpm = load_rna_tpm(path)
        for gene, value in tpm.items():
            acc[gene] = acc.get(gene, 0.0) + value
            counts[gene] = counts.get(gene, 0) + 1
    return {g: acc[g] / counts[g] for g in acc}


CONTACT_FILES = {
    "GM12878_NlaIII": "geo/GM12878_NlaIII_fragment_alignments.csv.gz",
    "GM12878_HindIII": "geo/GM12878_HindIII_fragment_alignments.csv.gz",
}

_EDGE_CACHE: dict = {}


def load_cached_edges(cfg: dict, library: str):
    if library in _EDGE_CACHE:
        return _EDGE_CACHE[library]
    raw = ROOT / cfg["paths"]["raw"]
    contact_path = raw / CONTACT_FILES[library]
    print(f"[build] loading contacts {library} from {contact_path}")
    edges = load_hyperedges(
        contact_path,
        resolution=int(cfg["resolution_bp"]),
        min_mapq=int(cfg["min_mapq"]),
        percentile=float(cfg["pair_percentile"]),
    )
    _EDGE_CACHE[library] = edges
    print(f"[build] {library}: {len(edges)} unique filtered hyperedges")
    return edges


def build_library(cfg: dict, library: str, epigenome: str) -> dict:
    raw = ROOT / cfg["paths"]["raw"]
    resolution = int(cfg["resolution_bp"])
    chrom_sizes = load_chrom_sizes(raw / "annotation" / "hg38.chrom.sizes")
    n_bins = autosome_bins(chrom_sizes, resolution)
    edges = load_cached_edges(cfg, library)
    graphs = build_chrom_hypergraphs(edges, n_bins, min_order=2)
    print(f"[build] loading ENCODE tracks for {epigenome}")
    tracks = load_all_tracks({k: str(v) for k, v in encode_paths(raw, epigenome).items()}, n_bins, resolution)
    genes = parse_gencode_tss(raw / "annotation" / "gencode.v43.basic.annotation.gtf.gz")
    tpm = average_tpm(rna_paths(raw, epigenome))
    gene_bins = gene_bin_expression(genes, tpm, n_bins, resolution, float(cfg["tpm_threshold"]))

    bundle = {"library": library, "epigenome": epigenome, "resolution": resolution, "chroms": {}}
    cluster_labels = {}
    for chrom, graph in graphs.items():
        X = assemble_node_features(graph, tracks, gene_bins)
        labels = cluster_flags(graph, X, FEATURE_INDEX)
        cluster_labels[chrom] = labels
        bundle["chroms"][chrom] = {
            "n_nodes": graph.n_nodes,
            "hyperedges": graph.hyperedges,
            "incidence": graph.incidence,
            "X": X,
            "labels": labels,
            "entropy": hypergraph_entropy(graph.incidence),
            "order_hist": order_histogram(graph.hyperedges, max_order=8),
        }
        print(
            f"  {chrom}: n={graph.n_nodes} m={len(graph.hyperedges)} "
            f"k>=3={(np.array([len(e) for e in graph.hyperedges])>=3).sum()} "
            f"clusters={int(labels['cluster'].sum())} entropy={bundle['chroms'][chrom]['entropy']:.3f}"
        )
    bundle["cluster_summary"] = summarize_clusters(graphs, cluster_labels)
    return bundle


def main(config_path: Path | None = None):
    cfg_path = config_path or ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    out_dir = ROOT / cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("GM12878_NlaIII", "GM12878"),
        ("GM12878_NlaIII", "IMR90"),
        ("GM12878_HindIII", "GM12878"),
    ]
    index = {}
    for library, epigenome in jobs:
        key = f"{library}__{epigenome}"
        bundle = build_library(cfg, library, epigenome)
        dest = out_dir / f"{key}.pkl"
        with open(dest, "wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
        summary = {
            "file": str(dest.relative_to(ROOT)),
            "cluster_summary": bundle["cluster_summary"],
            "entropy": {c: float(v["entropy"]) for c, v in bundle["chroms"].items()},
            "n_edges": {c: len(v["hyperedges"]) for c, v in bundle["chroms"].items()},
        }
        (out_dir / f"{key}.summary.json").write_text(json.dumps(summary, indent=2))
        index[key] = summary
        print(f"[build] wrote {dest}")
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
