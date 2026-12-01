import json
from pathlib import Path

import numpy as np

from recsys.evaluate import evaluate
from recsys.features import FEATURES
from recsys.training import make_batch_pool


def test_training_writes_model_and_metadata(trained, settings):
    model, meta = trained
    assert Path(settings.model_path).exists()
    saved = json.loads((Path(settings.model_path).parent / "homepage_model_config.json").read_text())
    assert saved["features"] == FEATURES
    assert meta["training_positives"] > 0


def test_batch_pool_has_labels_and_counts_all_purchases(events, settings):
    pool, n_pos_all = make_batch_pool(events, settings.test_cutoff, settings)
    assert set(pool["label"].unique()) <= {0, 1}
    assert pool["label"].sum() <= n_pos_all.sum()        # the pool can only miss purchases, never add them
    assert pool["user_id"].nunique() == len(n_pos_all)


def test_evaluation_table(events, ranker, settings):
    table = evaluate(events, settings, ranker)
    assert list(table.index) == ["static", "wis", "ml", "hybrid"]
    assert {"NDCG@10", "Recall@10", "Hit@10", "NDCG@20"} <= set(table.columns)
    assert ((table >= 0) & (table <= 1)).all().all()
    assert np.isfinite(table.to_numpy()).all()
