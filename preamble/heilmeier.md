# Heilmeier Catechism

**Project title.** Hypergraph Neural Networks for Predicting Multi-way Chromatin Interactions in the Human Genome

**Course.** MATH / BIOINF 540 — Mathematics of Biological Networks (Fall 2026)

**Foundation paper.** Dotson, Chen, Lindsly et al., *Deciphering multi-way interactions in the human genome*, Nature Communications 13:5498 (2022).

## 1. What are you trying to do?

Find the places in the genome where several regions meet at once *and those meetings are used for transcription*---the hubs that help a cell turn on the genes that make it that cell type.

No jargon version: DNA is not a loose string. In a living cell, several stretches of it can occupy the same spot in the nucleus while a gene is being read. Hi-C only sees pairs. We want to (i) score which groups of three to five 1 Mb stretches actually sit together, and (ii) mark which of those groups look like transcription hubs. The point is not the network for its own sake. It is to nominate regulatory hubs, and to stop treating inflated AUCs as if they already solved that problem.

## 2. How is it done today, and what are the limits of current practice?

- Classical Hi-C records only pairwise contacts, so simultaneous multi-way structure is lost.
- Dotson et al. represent observed Pore-C concatemers as an incidence matrix, filter noisy pairs, compute hypergraph entropy and similarity, and label transcription clusters by intersecting contacts with ATAC-seq, RNA Pol II, RNA-seq, and TF motifs. They do not predict missing hyperedges.
- MATCHA and EpiMCI train hypergraph neural nets to classify random k-tuples versus observed multi-way contacts. Reported AUCs near 0.98 are driven in part by easy negatives that ignore genomic distance. They do not recover Dotson transcription clusters, and they are not evaluated with the lab's entropy or hypergraph similarity measures.

## 3. What is new in your approach, and why do you think it will succeed?

1. **Hard negatives.** Distance-matched k-tuples and pairwise-but-not-multiway sets, not only random k-tuples. The headline is the drop from ~0.95 to ~0.68, not the easy AUC.
2. **A second task, with a leakage control.** Transcription-cluster versus non-functional observed contact, using the Dotson labeling rules. Pol II, RNA, and gene-count marks that define those labels are held out of a second HGNN so the cluster head cannot read the answer.
3. **Spectral incidence HGNN without test leakage.** Message passing on \(H_{\mathrm{supp}}\) only. Fiedler / truncated-SVD skip features and compartment PC1 come from \(L = D - H_{\mathrm{supp}} E^{-1} H_{\mathrm{supp}}^\top\), never from held-out hyperedges.
4. **Course-native evaluation with reference points.** Predicted hypergraphs are scored with hypergraph entropy against SVD, GCN, support-only, and random reconstructions, plus Surana–Chen–Rajapakse-style similarity. A 0.002 entropy gap with no baseline is not treated as evidence.

This should work because multi-way contacts are strongly structured by genomic distance, compartments (the Fiedler / PC1 axis), and local epigenomic activity. Those signals are exactly what the spectral features and ENCODE tracks provide.

## 4. Who cares? If you are successful, what difference will it make?

If a three-way contact is a transcription cluster, those loci are candidate co-regulators of cell identity. Predicting that from cheaper epigenomic maps, rather than from complete Pore-C in every cell type, would let us nominate hubs where multi-way sequencing was never done. If instead the model only works against random k-tuples, then MATCHA-style AUCs near 0.98 have been answering the wrong exam, and the field should stop treating multi-way prediction as solved. The difference this project makes is that distinction.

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
