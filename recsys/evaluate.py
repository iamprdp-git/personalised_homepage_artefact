"""Offline evaluation of the four homepage modes on the test week.

Run from the artefact folder:   python -m recsys.evaluate
"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import Settings, load_settings
from .metrics import homepage_metrics
from .ranker import MODES, Ranker
from .training import load_events, make_batch_pool


def evaluate(events: pd.DataFrame, cfg: Settings, ranker: Ranker, ks=(10, 20)) -> pd.DataFrame:
    """Mean per-customer metrics for every mode over all customers who purchased in the test week."""
    pool, n_pos_all = make_batch_pool(events, cfg.test_cutoff, cfg)
    rows = {}
    for mode in MODES:
        pool["_score"] = ranker.score(pool, mode)
        per_user = homepage_metrics(pool, "_score", n_pos_all, ks=ks, seed=cfg.seed)
        rows[mode] = per_user.mean()
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(description="Evaluate static / WIS / ML / hybrid homepages.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    events = load_events(cfg.resolve(cfg.events_path))
    ranker = Ranker.load(cfg.resolve(cfg.model_path))
    table = evaluate(events, cfg, ranker)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(table)


if __name__ == "__main__":
    main()
