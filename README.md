# Hypergraph Neural Networks for Predicting Multi-way Chromatin Interactions

MATH/BIOINF 540 final project. Builds on Dotson, Chen, Lindsly et al., *Deciphering multi-way interactions in the human genome*, Nature Communications (2022).

The paper represents Pore-C contacts as an incidence-matrix hypergraph, computes Laplacian entropy, and labels transcription clusters. This repository adds the prediction step they pointed to but did not implement: a spectral incidence HGNN that scores $k$-way contacts and cluster membership, evaluated with **hard genomic negatives**, not only random $k$-tuples.

## What is novel here

- Distance-matched and pairwise-but-not-multiway negatives (random negatives give AUC ~0.95; pairwise-not-multiway drops to ~0.69).
- A second task: Dotson-style transcription clusters vs non-functional contacts.
- Message passing on the same incidence matrix \(H\) and Laplacian \(L = D - HE^{-1}H^\top\) used in the paper, with Fiedler/SVD skip features.
- Evaluation with hypergraph entropy and spectral similarity, plus a HAT-style SVD logistic baseline.

## Results (chromosome-held-out chr21–22)

| Model | AUC random | AUC distance | AUC pairwise≠multiway | Cluster AUC (val) |
|---|---:|---:|---:|---:|
| Spectral HGNN | 0.953 | 0.868 | 0.693 | 0.882 |
| Clique-expansion GCN | 0.954 | 0.872 | 0.699 | 0.820 |
| SVD / HAT logistic | 0.907 | 0.705 | 0.692 | 0.568 |

chr22 predicted vs observed hypergraph entropy: 3.375 vs 3.377 (similarity 0.83).

## Repository layout

```
preamble/heilmeier.md     Heilmeier catechism
paper/main.tex            Course report
src/chromhgnn/            Library (contacts, hypergraphs, models, eval)
scripts/download_data.py  GEO + ENCODE + GENCODE
scripts/run_pipeline.py   Build hypergraphs, train, figures
figures/                  Report figures
results/metrics.json      Numeric results
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data already used for the report live under `data/raw/` (GEO fragment alignments, ENCODE peaks/RNA, GENCODE GTF). To re-download:

```bash
python scripts/download_data.py
```

GSE211897 fibroblast MATLAB tables download as well. They are MATLAB `table` / MCOS objects and need MATLAB to parse (`v1234_np_uniqueIDs.mat`). The executable pipeline uses public GM12878 Pore-C fragment alignments from Deshpande et al. (the B-lymphocyte dataset in Dotson et al.) plus IMR-90 ENCODE tracks from their Table 2.

## Run

```bash
export PYTHONPATH=src MPLBACKEND=Agg
python scripts/run_pipeline.py
```

Or step by step:

```bash
PYTHONPATH=src python -c "from chromhgnn.build import main; main()"
PYTHONPATH=src python -c "from chromhgnn.train_eval import run; run()"
PYTHONPATH=src python -c "from chromhgnn.figures import main; main()"
```

Compile the report:

```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Scope

- Resolution: 1 Mb autosomes. Contact orders \(k=3,4,5\).
- Train chr1–18, validate chr19–20, test chr21–22.
- Do not re-align raw Nanopore FASTQs.
- Do not lead with AUC against random $k$-tuples.
