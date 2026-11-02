# Heilmeier Catechism

**Project title.** Hypergraph Neural Networks for Predicting Multi-way Chromatin Interactions in the Human Genome

**Course.** MATH / BIOINF 540 — Mathematics of Biological Networks (Fall 2026)

**Foundation paper.** Dotson, Chen, Lindsly et al., *Deciphering multi-way interactions in the human genome*, Nature Communications 13:5498 (2022).

## 1. What are you trying to do?

From epigenomic features and an incomplete Pore-C hypergraph, predict which sets of genomic loci form simultaneous multi-way chromatin contacts, and which of those contacts are cell-type-specific transcription clusters.

No jargon version: the genome folds so that more than two places can touch at once. We want a model that, looking at a 1 Mb stretch of DNA and its activity marks, can guess which groups of three, four, or five stretches sit together, and which of those groups are actually used for transcription.

## 2. How is it done today, and what are the limits of current practice?

- Classical Hi-C records only pairwise contacts, so simultaneous multi-way structure is lost.
- Dotson et al. represent observed Pore-C concatemers as an incidence matrix, filter noisy pairs, compute hypergraph entropy and similarity, and label transcription clusters by intersecting contacts with ATAC-seq, RNA Pol II, RNA-seq, and TF motifs. They do not predict missing hyperedges.
- MATCHA and EpiMCI train hypergraph neural nets to classify random k-tuples versus observed multi-way contacts. Reported AUCs near 0.98 are driven in part by easy negatives that ignore genomic distance. They do not recover Dotson transcription clusters, and they are not evaluated with the lab's entropy or hypergraph similarity measures.

## 3. What is new in your approach, and why do you think it will succeed?

1. **Hard negatives.** Distance-matched k-tuples and pairwise-but-not-multiway sets, not only random k-tuples.
2. **A second task.** Transcription-cluster versus non-functional observed contact, using the Dotson labeling rules.
3. **Spectral incidence HGNN.** Message passing on the same incidence matrix \(H\) used in the paper, with Fiedler / truncated-SVD skip features from the hypergraph Laplacian \(L = D - H E^{-1} H^\top\).
4. **Course-native evaluation.** Predicted hypergraphs are scored with hypergraph entropy, Surana–Chen–Rajapakse-style similarity, CTCF/cohesin enrichment, and a HAT-style SVD hyperlink baseline — not AUC alone.

This should work because multi-way contacts are strongly structured by genomic distance, compartments (the Fiedler / PC1 axis), and local epigenomic activity. Those signals are exactly what the spectral features and ENCODE tracks provide.

## 4. Who cares? If you are successful, what difference will it make?

The project closes the prediction step that Dotson et al. explicitly left to neural methods (their citation of MATCHA). It connects HGNNs to the spectral, entropy, and incidence-matrix language of MATH 540, and it asks a biological question the earlier HGNNs do not: which predicted multi-way hubs look like transcription clusters that define cell identity.

## 5. What are the risks?

- GSE211897 fibroblast contacts are stored as MATLAB `table` objects that Python cannot read without MATLAB; the executable pipeline therefore uses public GM12878 Pore-C fragment alignments from the same experimental family (Deshpande et al.), with IMR-90 ENCODE tracks for a second epigenome.
- High AUC on random negatives is easy and scientifically weak.
- 100 kb genome-wide k-tuple enumeration is combinatorial; we stay at 1 Mb and score sampled candidates.
- A small HGNN may not beat a spectral logistic baseline on hard negatives. That outcome is still a result.

## 6. How much will it cost?

Public GEO / ENCODE data, one laptop or Great Lakes CPU node, and a Python environment (NumPy, SciPy, PyTorch). No new sequencing.

## 7. How long will it take?

Six weeks from 2 November through the course deadline (historically 17 December, no extensions).

## 8. What are the mid-term and final exams for success?

- **Mid-term.** On chromosome 22 at 1 Mb, the HGNN beats SVD/HAT logistic regression and a clique-expansion GCN on distance-matched and pairwise-but-not-multiway negatives.
- **Final.** Chromosome-held-out evaluation (train chr1–18, test chr21–22), transcription-cluster recovery, entropy / similarity of predicted versus observed hypergraphs, CTCF/cohesin enrichment, and a chr22 motif case study in the style of Dotson et al. Figures 3 and 7.

## Locked scope

| Choice | Decision |
|---|---|
| Resolution | 1 Mb (chr22 prototype, autosomes for splits) |
| Contact orders | \(k = 3,4,5\) |
| Primary contacts | GM12878 NlaIII Pore-C fragment alignments (GEO GSM4490689) |
| Second library | GM12878 HindIII (replication / denoising split) |
| Epigenomes | GM12878 and IMR-90 ENCODE tracks from Dotson Table 2 |
| Software | Python / PyTorch; HAT-style SVD baseline implemented in-package |
| Not in scope | Re-alignment of raw Nanopore FASTQs; genome-wide 100 kb |
