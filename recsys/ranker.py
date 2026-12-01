"""Stage 2: ranking. Static popularity, WIS rules, the XGBoost model, and the hybrid cold-start policy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES

MODES = ("static", "wis", "ml", "hybrid")


def score_static(pool: pd.DataFrame) -> np.ndarray:
    """Same ordering for everyone: products ranked by global popularity."""
    return 1.0 / pool["pop_rank"].to_numpy(dtype="float64")


def score_wis(pool: pd.DataFrame) -> np.ndarray:
    """Weighted Interaction Scoring (view 1, cart 5, purchase 10); popularity breaks ties."""
    wis = (pool["n_views"] + 5 * pool["n_carts"] + 10 * pool["n_purchases_prior"]).to_numpy(dtype="float64")
    return wis + 0.5 / pool["pop_rank"].to_numpy(dtype="float64")


class Ranker:
    """Wraps the trained XGBoost model and exposes one scoring function for all four modes."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path: str | Path) -> "Ranker":
        import xgboost as xgb
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}. Train it with `python -m recsys.train` "
                "or export it from notebook 03.")
        model = xgb.XGBClassifier()
        model.load_model(str(path))
        return cls(model)

    def score_ml(self, pool: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(pool[FEATURES])[:, 1]

    def score(self, pool: pd.DataFrame, mode: str) -> np.ndarray:
        if mode == "static":
            return score_static(pool)
        if mode == "wis":
            return score_wis(pool)
        if mode == "ml":
            return self.score_ml(pool)
        if mode == "hybrid":
            # returning customers get the ML ranking, brand-new visitors get the popularity ranking
            cold = (pool["has_history"].to_numpy() == 0)
            if cold.all():
                return score_static(pool)
            ml = self.score_ml(pool)
            return np.where(cold, score_static(pool), ml)
        raise ValueError(f"Unknown mode: {mode!r}. Use one of {MODES}.")


def order_by_score(pool: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Indices that sort the pool by score (highest first); ties are broken by product id for determinism."""
    return np.lexsort((pool["product_id"].to_numpy(), -np.asarray(scores, dtype="float64")))
