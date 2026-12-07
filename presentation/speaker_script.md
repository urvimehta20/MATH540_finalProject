# Speaker script — 3 minutes

Five slides. Speak these sentences; do not add. Target ~110 words/min.

**Clock:** 0:00 title · 0:15 problem · 0:45 what I ran · 1:35 result · 2:30 takeaways · 3:00 stop.

If you run long, skip the entropy sentence on slide 3.

---

**1 Title** (15s)

I’m Urvi. MATH 540 final, building on Dotson, Chen, and Lindsly. The question is not whether I trained an HGNN. It is: do published AUCs near 0.98 mean multi-way chromatin prediction is solved?

**2 Problem** (30s)

Hi-C only sees pairs — you cannot tell a three-way meeting from three loops. Pore-C sees a simultaneous contact: one read is a hyperedge. Prior models report 0.98 against random groups of loci. That exam rewards genomic distance, not multi-way structure.

**3 What I ran** (50s)

I built one-megabase incidence hypergraphs from GM12878 Pore-C, orders 3 to 5, chromosome-held-out. Same Laplacian as class; spectral features from support hyperedges only.

Four experiments. One: an incidence HGNN versus a clique GCN and SVD logistic. Two: three negatives — random, distance-matched, and pairwise-but-not-multiway. Three: a second head for transcription hubs, retrained without Pol II and RNA so it cannot cheat. Four: predicted hypergraphs scored with entropy against a random reconstruction, not just against the observed graph.

**4 Result** (55s)

Left bars: random negatives, AUC 0.95 — the published exam. Right bars: every pair already touches, the group does not. That is the fair exam: 0.68. The red bars are a pairwise GCN. They match the HGNN.

So at one megabase, most of “predict the hyperedge” is distance plus the pairwise backbone.

**5 Takeaways** (30s)

Published AUCs were an easy exam. A pairwise graph is enough for contacts. What still works is biological: tagging transcription hubs, 0.88, still 0.85 after holding out Pol II and RNA.

Bottom line: evaluation protocol, not architecture, decides whether this problem looks solved. Thank you.
