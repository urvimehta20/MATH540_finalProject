"""Train spectral HGNN and baselines; evaluate contacts, clusters, entropy, enrichment."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from .baselines import fit_svd_logistic, predict_svd_logistic
from .hypergraph import clique_adjacency, hypergraph_entropy, hypergraph_similarity, incidence_from_edges, spectral_features
from .metrics import binary_scores, enrichment, precision_at_k, roc_pr_points
from .models import CliqueGCN, SpectralHGNN
from .negatives import build_examples

ROOT = Path(__file__).resolve().parents[2]


def _as_tensor(x, device):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=device)


def split_edges(edges: Sequence[Tuple[int, ...]], seed: int, frac=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(edges))
    n = len(idx)
    n_train = int(frac[0] * n)
    n_val = int(frac[1] * n)
    train = [edges[i] for i in idx[:n_train]]
    val = [edges[i] for i in idx[n_train : n_train + n_val]]
    test = [edges[i] for i in idx[n_train + n_val :]]
    return train, val, test


def pack_xy(pos, negs_by_type, neg_types: List[str]):
    edges = list(pos)
    y = [1] * len(pos)
    tags = ["pos"] * len(pos)
    for t in neg_types:
        edges.extend(negs_by_type[t])
        y.extend([0] * len(negs_by_type[t]))
        tags.extend([t] * len(negs_by_type[t]))
    return edges, np.array(y), np.array(tags)


def examples_for_graph(graph_like, cfg, seed):
    from .hypergraph import ChromosomeHypergraph

    graph = ChromosomeHypergraph(
        chrom="tmp",
        n_nodes=graph_like["n_nodes"],
        hyperedges=graph_like["hyperedges"],
        incidence=graph_like["incidence"],
    )
    return build_examples(
        graph,
        min_order=int(cfg["min_order"]),
        max_order=int(cfg["max_order"]),
        per_positive=int(cfg["negatives"]["per_positive"]),
        seed=seed,
    )


def collect_split_examples(bundle, chroms, cfg, seed_offset=0):
    """Within each chromosome, hold out hyperedges; H_support from the train split."""
    packed = []
    for i, chrom in enumerate(chroms):
        if chrom not in bundle["chroms"]:
            continue
        rec = bundle["chroms"][chrom]
        edges = [e for e in rec["hyperedges"] if int(cfg["min_order"]) <= len(e) <= int(cfg["max_order"])]
        if len(edges) < 8:
            continue
        train_e, val_e, test_e = split_edges(edges, seed=cfg["seed"] + seed_offset + i)
        H_support = incidence_from_edges(rec["n_nodes"], train_e)
        # Build negatives against the full observed set so we do not accidentally
        # sample a true contact that was assigned to another split.
        fake = {"n_nodes": rec["n_nodes"], "hyperedges": rec["hyperedges"], "incidence": rec["incidence"]}
        ex = examples_for_graph(fake, cfg, seed=cfg["seed"] + 1000 + i)
        packed.append(
            {
                "chrom": chrom,
                "X": rec["X"],
                "H_support": H_support,
                "A_support": clique_adjacency(H_support),
                "spec": spectral_features(H_support, k=int(cfg["model"]["spectral_dim"])),
                "labels": rec["labels"],
                "all_edges": rec["hyperedges"],
                "train_e": train_e,
                "val_e": val_e,
                "test_e": test_e,
                "examples": ex,
                "entropy_obs": rec["entropy"],
            }
        )
    return packed


def flatten_examples(packed, split: str, k_list, neg_types):
    xs = []
    for item in packed:
        for k in k_list:
            block = item["examples"][k]
            if split == "train":
                pos = [e for e in item["train_e"] if len(e) == k]
            elif split == "val":
                pos = [e for e in item["val_e"] if len(e) == k]
            else:
                pos = [e for e in item["test_e"] if len(e) == k]
            # use a matching number of negatives from the pre-sampled pools
            n_neg = min(len(block["neg"][neg_types[0]]), max(1, len(pos) * int(4)))
            negs = {t: block["neg"][t][:n_neg] for t in neg_types}
            edges, y, tags = pack_xy(pos, negs, neg_types)
            xs.append((item, edges, y, tags, k))
    return xs


def torch_train(model, kind: str, packed, cfg, device, k_list, neg_types):
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["model"]["lr"]), weight_decay=float(cfg["model"]["weight_decay"]))
    history = []
    for epoch in range(int(cfg["model"]["epochs"])):
        model.train()
        losses = []
        for item in packed:
            X = _as_tensor(np.concatenate([item["X"], item["spec"]], axis=1), device)
            if kind == "hgnn":
                H = _as_tensor(item["H_support"], device)
                z = model.encode(X, H)
            else:
                A = _as_tensor(item["A_support"], device)
                z = model.encode(X, A)
            edges, y, tags = pack_from_item(item, "train", k_list, neg_types)
            if len(edges) < 4:
                continue
            # Subsample so CPU training stays within a course-project wall clock.
            if len(edges) > 512:
                pick = np.random.default_rng(epoch + 17).choice(len(edges), size=512, replace=False)
                edges = [edges[i] for i in pick]
                y = y[pick]
            logits = model.score_batch(z, edges)
            y_t = torch.tensor(y, dtype=torch.float32, device=device)
            loss_contact = F.binary_cross_entropy_with_logits(logits[:, 0], y_t)
            cluster_y = cluster_targets(item, edges)
            observed = set(item["all_edges"])
            mask = torch.tensor([tuple(e) in observed for e in edges], device=device, dtype=torch.float32)
            if mask.sum() > 0:
                loss_cluster = F.binary_cross_entropy_with_logits(
                    logits[:, 1], torch.tensor(cluster_y, device=device, dtype=torch.float32)
                )
                loss = loss_contact + 0.5 * (loss_cluster * mask).sum() / mask.sum()
            else:
                loss = loss_contact
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        history.append(float(np.mean(losses) if losses else 0.0))
        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1:03d} loss={history[-1]:.4f}")
    return history


def pack_from_item(item, split, k_list, neg_types):
    pos = []
    key = {"train": "train_e", "val": "val_e", "test": "test_e"}[split]
    for e in item[key]:
        if e and min(k_list) <= len(e) <= max(k_list):
            pos.append(e)
    negs = {t: [] for t in neg_types}
    per = 2 if split == "train" else 4
    for k in k_list:
        block = item["examples"][k]
        k_pos = [e for e in pos if len(e) == k]
        take = max(len(k_pos) * per, 0)
        for t in neg_types:
            negs[t].extend(block["neg"][t][:take])
    return pack_xy(pos, negs, neg_types)


def cluster_targets(item, edges: List[Sequence[int]]) -> List[float]:
    edge_to_j = {tuple(e): j for j, e in enumerate(item["all_edges"])}
    y = []
    lab = item["labels"]["cluster"]
    for e in edges:
        j = edge_to_j.get(tuple(e))
        y.append(float(lab[j]) if j is not None else 0.0)
    return y


@torch.no_grad()
def predict_model(model, kind, item, edges, device):
    model.eval()
    X = _as_tensor(np.concatenate([item["X"], item["spec"]], axis=1), device)
    if kind == "hgnn":
        z = model.encode(X, _as_tensor(item["H_support"], device))
    else:
        z = model.encode(X, _as_tensor(item["A_support"], device))
    logits = model.score_batch(z, edges)
    return torch.sigmoid(logits).cpu().numpy()


def score_split(packed, split, k_list, neg_types, scorers, device):
    """scorers: dict name -> callable(item, edges)-> (n, n_heads) scores in [0,1]."""
    report = {}
    curves = {}
    for name, fn in scorers.items():
        y_all = []
        s_all = []
        tags_all = []
        k_all = []
        cluster_y = []
        cluster_s = []
        for item in packed:
            edges, y, tags = pack_from_item(item, split, k_list, neg_types)
            if not edges:
                continue
            scores = fn(item, edges)
            y_all.append(y)
            s_all.append(scores[:, 0])
            tags_all.append(tags)
            k_all.append(np.array([len(e) for e in edges]))
            obs_mask = np.array([tuple(e) in set(item["all_edges"]) for e in edges])
            if obs_mask.any():
                cluster_y.append(np.array(cluster_targets(item, edges))[obs_mask])
                cluster_s.append(scores[obs_mask, 1] if scores.shape[1] > 1 else scores[obs_mask, 0])
        if not y_all:
            continue
        y_all = np.concatenate(y_all)
        s_all = np.concatenate(s_all)
        tags_all = np.concatenate(tags_all)
        k_all = np.concatenate(k_all)
        report[name] = {"overall": binary_scores(y_all, s_all)}
        for t in ["random", "distance", "pairwise"]:
            mask = (tags_all == "pos") | (tags_all == t)
            report[name][t] = binary_scores(y_all[mask], s_all[mask])
            if t == "distance":
                curves[name] = roc_pr_points(y_all[mask], s_all[mask])
                curves[name]["y"] = y_all[mask]
                curves[name]["s"] = s_all[mask]
        report[name]["by_k"] = {}
        for k in k_list:
            mask = k_all == k
            if mask.sum():
                report[name]["by_k"][str(k)] = binary_scores(y_all[mask], s_all[mask])
        if cluster_y:
            cy = np.concatenate(cluster_y)
            cs = np.concatenate(cluster_s)
            report[name]["cluster"] = binary_scores(cy, cs)
            report[name]["cluster"]["precision_at_50"] = precision_at_k(cy, cs, 50)
    return report, curves


def predicted_hypergraph(item, scorer, k=3, top_frac=1.0):
    """Keep support edges plus high-scoring test positives for entropy diagnostics."""
    test_pos = [e for e in item["test_e"] if len(e) == k]
    if not test_pos:
        edges = list(item["train_e"])
        return incidence_from_edges(item["X"].shape[0], edges)
    scores = scorer(item, test_pos)[:, 0]
    keep = [e for e, s in zip(test_pos, scores) if s >= 0.5]
    edges = list(item["train_e"]) + keep
    return incidence_from_edges(item["X"].shape[0], edges)


def enrichment_table(item):
    lab = item["labels"]
    orders = np.array([len(e) for e in item["all_edges"]])
    cluster = lab["cluster"]
    non = ~cluster
    return {
        "ctcf": enrichment(lab["has_ctcf"][cluster], lab["has_ctcf"][non]),
        "cohesin": enrichment(lab["has_cohesin"][cluster], lab["has_cohesin"][non]),
        "n_cluster": int(cluster.sum()),
        "n_noncluster": int(non.sum()),
        "n_kge3": int((orders >= 3).sum()),
    }


def run(config_path: Path | None = None):
    cfg = yaml.safe_load((config_path or ROOT / "configs" / "default.yaml").read_text())
    processed = ROOT / cfg["paths"]["processed"]
    results_dir = ROOT / cfg["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    k_list = list(range(int(cfg["min_order"]), int(cfg["max_order"]) + 1))
    neg_types = list(cfg["negatives"]["types"])

    with open(processed / "GM12878_NlaIII__GM12878.pkl", "rb") as handle:
        gm = pickle.load(handle)
    with open(processed / "GM12878_NlaIII__IMR90.pkl", "rb") as handle:
        imr = pickle.load(handle)

    train_chroms = cfg["chromosomes"]["train"]
    val_chroms = cfg["chromosomes"]["val"]
    test_chroms = cfg["chromosomes"]["test"]
    train_p = collect_split_examples(gm, train_chroms, cfg, seed_offset=0)
    val_p = collect_split_examples(gm, val_chroms, cfg, seed_offset=50)
    test_p = collect_split_examples(gm, test_chroms, cfg, seed_offset=100)
    print(f"[train] graphs train/val/test = {len(train_p)}/{len(val_p)}/{len(test_p)}")

    in_dim = train_p[0]["X"].shape[1] + train_p[0]["spec"].shape[1]
    hgnn = SpectralHGNN(in_dim, hidden_dim=int(cfg["model"]["hidden_dim"]), n_layers=int(cfg["model"]["n_layers"]), dropout=float(cfg["model"]["dropout"]))
    gcn = CliqueGCN(in_dim, hidden_dim=int(cfg["model"]["hidden_dim"]), dropout=float(cfg["model"]["dropout"]))
    print("[train] Spectral HGNN")
    hist_h = torch_train(hgnn, "hgnn", train_p, cfg, device, k_list, neg_types)
    print("[train] Clique-expansion GCN")
    hist_g = torch_train(gcn, "gcn", train_p, cfg, device, k_list, neg_types)

    # SVD / HAT logistic baseline trained on flattened train examples
    pos, neg = [], []
    X_ex, spec_ex = [], []
    for item in train_p:
        edges, y, tags = pack_from_item(item, "train", k_list, neg_types)
        for e, yi in zip(edges, y):
            if yi == 1:
                pos.append(e)
                X_ex.append(item)
            else:
                neg.append((item, e))
        # keep associated features per edge via the parent item; fit on concatenated
    # Fit one logistic model per chromosome graph using that graph's features
    svd_models = {}
    for item in train_p:
        edges, y, tags = pack_from_item(item, "train", k_list, neg_types)
        p = [e for e, yi in zip(edges, y) if yi == 1]
        n = [e for e, yi in zip(edges, y) if yi == 0]
        if len(p) < 3 or len(n) < 3:
            continue
        svd_models[item["chrom"]] = fit_svd_logistic(item["X"], item["spec"], p, n)

    def svd_score(item, edges):
        key = item["chrom"]
        model = svd_models.get(key) or next(iter(svd_models.values()))
        s = predict_svd_logistic(model, item["X"], item["spec"], edges)
        # no cluster head: copy contact score
        return np.stack([s, s], axis=1)

    def hgnn_score(item, edges):
        return predict_model(hgnn, "hgnn", item, edges, device)

    def gcn_score(item, edges):
        return predict_model(gcn, "gcn", item, edges, device)

    scorers = {"hgnn": hgnn_score, "gcn": gcn_score, "svd": svd_score}
    test_report, test_curves = score_split(test_p, "test", k_list, neg_types, scorers, device)
    val_report, _ = score_split(val_p, "val", k_list, neg_types, scorers, device)

    # Entropy / similarity on chr22 predicted hypergraphs
    spectral_diag = {}
    for item in test_p:
        obs_H = incidence_from_edges(item["X"].shape[0], item["train_e"] + item["val_e"] + item["test_e"])
        diag = {"observed_entropy": hypergraph_entropy(obs_H)}
        for name, fn in scorers.items():
            pred_H = predicted_hypergraph(item, fn, k=3)
            diag[name] = {
                "entropy": hypergraph_entropy(pred_H),
                "similarity_to_obs": hypergraph_similarity(obs_H, pred_H, k=int(cfg["model"]["spectral_dim"])),
            }
        spectral_diag[item["chrom"]] = diag

    # Enrichment on observed labels
    enrich = {item["chrom"]: enrichment_table(item) for item in train_p + val_p + test_p}

    # Cross-epigenome cluster transfer: same contacts, IMR-90 labels
    transfer = {}
    imr_test = collect_split_examples(imr, test_chroms, cfg, seed_offset=100)
    # reuse GM12878-trained HGNN but IMR-90 node features
    for gm_item, imr_item in zip(test_p, imr_test):
        edges = [e for e in gm_item["test_e"] if e]
        if not edges:
            continue
        # cluster labels from each epigenome on the union of observed edges
        def lab_of(item, eds):
            return np.array(cluster_targets(item, eds))

        # score IMR features with GM-trained model by swapping X/spec
        swap = dict(gm_item)
        swap["X"] = imr_item["X"]
        swap["spec"] = spectral_features(gm_item["H_support"], k=int(cfg["model"]["spectral_dim"]))
        scores = hgnn_score(swap, edges)
        y_gm = lab_of(gm_item, edges)
        y_imr = lab_of(imr_item, edges)
        transfer[gm_item["chrom"]] = {
            "cluster_auc_gm_labels": binary_scores(y_gm, scores[:, 1]) if y_gm.size else {},
            "cluster_auc_imr_labels": binary_scores(y_imr, scores[:, 1]) if y_imr.size else {},
            "label_jaccard": float(
                np.logical_and(y_gm > 0, y_imr > 0).sum() / max(np.logical_or(y_gm > 0, y_imr > 0).sum(), 1)
            ),
            "n": int(len(edges)),
        }

    out = {
        "val": val_report,
        "test": test_report,
        "history": {"hgnn": hist_h, "gcn": hist_g},
        "spectral": spectral_diag,
        "enrichment": enrich,
        "transfer": transfer,
        "test_chroms": [p["chrom"] for p in test_p],
        "n_train_graphs": len(train_p),
    }
    # numpy-safe JSON
    def _conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(o)

    (results_dir / "metrics.json").write_text(json.dumps(out, indent=2, default=_conv))
    with open(results_dir / "curves.pkl", "wb") as handle:
        pickle.dump({"test_curves": test_curves, "test_packed_meta": [
            {"chrom": p["chrom"], "n_nodes": p["X"].shape[0], "n_train": len(p["train_e"]), "n_test": len(p["test_e"]), "order_hist": np.bincount([len(e) for e in p["all_edges"]], minlength=9)}
            for p in test_p
        ], "gm_chr22": next((p for p in test_p if p["chrom"] == "chr22"), None)}, handle)
    torch.save({"hgnn": hgnn.state_dict(), "gcn": gcn.state_dict(), "in_dim": in_dim}, results_dir / "models.pt")
    print("[train] wrote", results_dir / "metrics.json")
    return out


if __name__ == "__main__":
    run()
