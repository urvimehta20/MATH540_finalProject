# Hypergraph Neural Networks for Predicting Multi-way Chromatin Interactions

MATH/BIOINF 540 final project. Builds on Dotson, Chen, Lindsly et al., *Deciphering multi-way interactions in the human genome*, Nature Communications (2022).

**Why.** Genes that define cell identity are transcribed at hubs where several DNA regions occupy the same nuclear volume. Hi-C cannot see those simultaneous meetings. This project asks which 3-, 4-, and 5-way Pore-C contacts look like transcription clusters, and whether published AUCs near 0.98 were measuring that biology or an easy negative-sampling trick.

The paper represents Pore-C contacts as an incidence-matrix hypergraph, computes Laplacian entropy, and labels transcription clusters. This repository adds the prediction step they pointed to but did not implement: a spectral incidence HGNN that scores $k$-way contacts and cluster membership, evaluated with **hard genomic negatives**, not only random $k$-tuples.

**Claim.** Random $k$-tuples inflate AUC to ~0.95; pairwise-but-not-multiway negatives drop the HGNN to ~0.68. That drop is the headline. Spectral features are computed only on the support incidence $H_{\mathrm{supp}}$ (held-out hyperedges never enter $L$). Cluster-head scores are reported after holding out the Pol II / RNA marks that define the labels. Entropy is reported against SVD, GCN, support-only, and random reconstructions.

## What is novel here

- Distance-matched and pairwise-but-not-multiway negatives (random negatives give AUC ~0.95; pairwise-not-multiway drops the HGNN to ~0.68).
- A second task: Dotson-style transcription clusters vs non-functional contacts.
- Message passing on the same incidence matrix \(H\) and Laplacian \(L = D - HE^{-1}H^\top\) used in the paper, with Fiedler/SVD skip features.
- Evaluation with hypergraph entropy and spectral similarity, plus a HAT-style SVD logistic baseline.

## Results (chromosome-held-out chr21–22)

| Model | AUC random | AUC distance | AUC pairwise≠multiway | Cluster AUC (val) |
|---|---:|---:|---:|---:|
| Spectral HGNN | 0.947 | 0.866 | 0.677 | 0.884 |
| Clique-expansion GCN | 0.956 | 0.866 | 0.711 | 0.847 |
| SVD / HAT logistic | 0.909 | 0.718 | 0.692 | 0.553 |

**Headline.** Random $k$-tuples → pairwise-but-not-multiway is $0.95 \to 0.68$. Cluster AUC stays $0.85$ when Pol II/RNA/gene counts are held out of training. chr22 entropy: observed $3.377$, HGNN $3.371$, random reconstruction $3.518$.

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
