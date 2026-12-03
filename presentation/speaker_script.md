# 3-minute speaker script

About 440 words. Speak at a steady pace; glance at the slides, do not read them. Times are targets, not a clock to watch.

---

**Slide 1 — Why, and the claim** (0:00–0:50)

Good morning. I am Urvi Mehta. This project asks a biological question, not an architectural one.

A cell does not run on pairwise DNA loops alone. The genes that make a B cell a B cell are transcribed at hubs — places in the nucleus where several stretches of DNA occupy the same volume at once. Hi-C only records pairs, so it cannot tell a true three-way meeting from three independent loops. Pore-C can.

Dotson, Chen, Lindsly, and the Rajapakse lab encoded those Pore-C meetings as a hypergraph, computed Laplacian entropy, and labeled transcription clusters. They pointed to neural prediction and then did not train a model. Later papers reported AUCs near 0.98. My claim is that those numbers were an easy exam.

Against random groups of loci, my model also hits 0.95. Against sets that already have every pairwise contact, but were never seen together, it falls to 0.68. That drop is the result.

---

**Slide 2 — What we built** (0:50–1:25)

The data are public GM12878 Pore-C, binned at 1 megabase, orders 3, 4, and 5. Nodes are bins. Hyperedges are filtered concatemers. The operators are the same as the paper: the incidence matrix H, and the Laplacian L equals D minus H E-inverse H-transpose.

Two tasks. Task A: is this set a simultaneous contact? Task B: if it is observed, is it a transcription cluster — open, Pol-II occupied, and containing at least two expressed genes.

I train on chromosomes 1 through 18 and test on 21 and 22. Spectral features — Fiedler vector and SVD — are computed only on the support hyperedges of that chromosome. Held-out contacts never enter L. Baselines are a clique-expansion GCN, which throws the hyperedges away, and a HAT-style SVD logistic.

---

**Slide 3 — Headline** (1:25–2:20)

Here is the exam MATCHA did not run. Random negatives, distance-matched negatives, and pairwise-but-not-multiway negatives.

Every model looks solved on the left. Distance matching already hurts. The rightmost group is the honest number: 0.68 for the HGNN, 0.71 for the GCN, 0.69 for SVD. They are the same.

That is not a failure of the HGNN. After the pair filter, many three-way contacts are already cliques in the pairwise graph. At one megabase, most of “predicting multi-way structure” is genomic distance plus the pairwise backbone. If we only report 0.95, we are answering the wrong question.

---

**Slide 4 — What remains** (2:20–3:00)

The question that still has a biological answer is: which observed meetings look like transcription hubs?

On validation chromosomes the cluster head reaches 0.88, against 0.55 for SVD. If I train a second network with Pol II, RNA, and gene counts removed — the marks that define the label — it stays at 0.85. So it is not reading the answer off the input. Entropy of predicted hypergraphs is near the observed 3.37; a random reconstruction jumps to 3.52. That random bar is the reference the 0.002 gap never had.

The takeaway: evaluation protocol decides whether multi-way prediction looks solved. Hard negatives, transcription-cluster labels, and spectral diagnostics — not the existence of another HGNN — are the contribution. Thank you.
