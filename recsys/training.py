"""Batch pipeline: build labelled candidate pools for a cut-off, and train the XGBoost ranker.

Run from the artefact folder:   python -m recsys.train
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings, load_settings
from .features import (FEATURES, build_pool, pool_sources, prepare_history, product_table, user_tables)


def load_events(path: str | Path) -> pd.DataFrame:
    """Load the user sample (parquet) and apply the same light cleaning as the notebooks."""
    events = pd.read_parquet(path)
    events["event_time"] = pd.to_datetime(events["event_time"], utc=True)
    events["brand"] = events["brand"].fillna("unknown")
    events["user_session"] = events["user_session"].fillna("missing_session")
    return events.sort_values("event_time").reset_index(drop=True)


def make_batch_pool(events: pd.DataFrame, cutoff, cfg: Settings, horizon_days: int | None = None):
    """Candidate pool + features + label for every customer who buys in the label window.

    Returns (pool, n_pos_all) where n_pos_all counts ALL purchases of each customer (whole catalogue).
    """
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    horizon = horizon_days or cfg.horizon_days
    end = cutoff + pd.Timedelta(days=horizon)

    hist = prepare_history(events, cutoff, cfg.lookback_days)
    prod = product_table(hist)
    pair, user, ucat, ubrand = user_tables(hist)
    pop_top, cat_top = pool_sources(prod, cfg)

    t = events["event_time"]
    fut = (events.loc[(t >= cutoff) & (t < end) & (events["event_type"] == "purchase"), ["user_id", "product_id"]]
           .drop_duplicates().assign(label=1))
    n_pos_all = fut.groupby("user_id").size().rename("n_pos_all")

    pool = build_pool(prod, pop_top, cat_top, pair, user, ucat, ubrand, n_pos_all.index, cfg)
    pool = pool.merge(fut, on=["user_id", "product_id"], how="left")
    pool["label"] = pool["label"].fillna(0).astype("int8")
    return pool, n_pos_all


def sample_negatives(pool: pd.DataFrame, neg_per_user: int, seed: int) -> pd.DataFrame:
    """Keep every positive and about neg_per_user random negatives per customer (training only)."""
    sizes = pool.groupby("user_id")["user_id"].transform("size")
    keep_p = np.minimum(1.0, neg_per_user / sizes)
    rng = np.random.default_rng(seed)
    keep = (pool["label"] == 1) | (rng.random(len(pool)) < keep_p)
    return pool[keep]


def train_model(events: pd.DataFrame, cfg: Settings, out_path: str | Path | None = None, verbose: bool = True):
    """Train XGBoost on the training week, early-stop on the validation week, and save the model."""
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    t0 = time.time()
    train_pool, _ = make_batch_pool(events, cfg.train_cutoff, cfg)
    val_pool, _ = make_batch_pool(events, cfg.val_cutoff, cfg)
    train_fit = sample_negatives(train_pool, cfg.neg_per_user, cfg.seed)
    val_fit = sample_negatives(val_pool, cfg.neg_per_user, cfg.seed)
    y_tr, y_va = train_fit["label"], val_fit["label"]
    if y_tr.sum() == 0:
        raise ValueError("No positive training examples: check the cut-off dates against the data.")
    params = dict(cfg.xgb_params)
    model = xgb.XGBClassifier(scale_pos_weight=float((y_tr == 0).sum() / max(y_tr.sum(), 1)),
                              n_jobs=-1, random_state=cfg.seed, **params)
    model.fit(train_fit[FEATURES], y_tr, eval_set=[(val_fit[FEATURES], y_va)], verbose=False)

    val_ap = float(average_precision_score(val_pool["label"], model.predict_proba(val_pool[FEATURES])[:, 1]))
    out_path = Path(out_path or cfg.resolve(cfg.model_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_path))
    meta = {"features": FEATURES, "settings": cfg.to_dict(), "validation_pr_auc": val_ap,
            "training_rows": int(len(train_fit)), "training_positives": int(y_tr.sum()),
            "trained_seconds": round(time.time() - t0, 1)}
    (out_path.parent / "homepage_model_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"Trained on {len(train_fit):,} rows ({int(y_tr.sum()):,} positives); validation PR-AUC {val_ap:.4f}")
        print(f"Model saved to {out_path} in {time.time() - t0:.0f}s")
    return model, meta


def main():
    parser = argparse.ArgumentParser(description="Train the homepage ranking model.")
    parser.add_argument("--config", default=None, help="path to config.json")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if not cfg.events_path:
        raise SystemExit("Set events_path in config.json to the parquet user sample (see README).")
    events = load_events(cfg.resolve(cfg.events_path))
    print(f"Loaded {len(events):,} events from {cfg.events_path}")
    train_model(events, cfg)


if __name__ == "__main__":
    main()
