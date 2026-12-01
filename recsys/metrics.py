"""Offline ranking metrics measured against ALL purchases of a customer (same definitions as notebook 03)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ndcg_at_k(ranked_labels, k: int) -> float:
    """NDCG@k for one ranked list of 0/1 labels (the ideal ordering puts all positives first)."""
    labels = np.asarray(ranked_labels, dtype=float)[:k]
    disc = 1.0 / np.log2(np.arange(2, len(labels) + 2))
    dcg = float((labels * disc).sum())
    n_pos = int(np.asarray(ranked_labels).sum())
    ideal = float((1.0 / np.log2(np.arange(2, min(n_pos, k) + 2))).sum())
    return dcg / ideal if ideal > 0 else 0.0


def homepage_metrics(pool: pd.DataFrame, score_col: str, n_pos_all: pd.Series, ks=(10, 20), seed: int = 42) -> pd.DataFrame:
    """Per-customer Precision@K, Recall@K, NDCG@K and HitRate@K against all purchases in the label window."""
    rng = np.random.default_rng(seed)
    x = pool[["user_id", "label", score_col]].copy()
    x["tie"] = rng.random(len(x))
    x = x.sort_values(["user_id", score_col, "tie"], ascending=[True, False, True])
    x["rank"] = x.groupby("user_id").cumcount() + 1
    users = n_pos_all.index
    cum_disc = np.cumsum(1.0 / np.log2(np.arange(2, max(ks) + 2)))
    out = pd.DataFrame(index=users)
    for k in ks:
        top = x[x["rank"] <= k]
        hits = top.groupby("user_id")["label"].sum().reindex(users).fillna(0)
        dcg = (top["label"] / np.log2(top["rank"] + 1)).groupby(top["user_id"]).sum().reindex(users).fillna(0)
        idcg = pd.Series(cum_disc[np.minimum(n_pos_all.to_numpy(), k) - 1], index=users)
        out[f"P@{k}"] = hits / k
        out[f"Recall@{k}"] = hits / n_pos_all
        out[f"NDCG@{k}"] = dcg / idcg
        out[f"Hit@{k}"] = (hits > 0).astype(float)
    return out
