"""Configuration for the personalised homepage service.

Settings can be changed in config.json (or the file named in the HOMEPAGE_CONFIG environment variable).
Relative paths are resolved from the artefact folder.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ARTEFACT_DIR = Path(__file__).resolve().parent.parent


def default_xgb_params() -> dict:
    return {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "early_stopping_rounds": 30,
        "tree_method": "hist",
    }


@dataclass
class Settings:
    # data and model locations
    events_path: str = ""                      # parquet file with the user sample of the REES46 events
    model_path: str = "models/xgb_homepage.json"
    # the demo "today": features use the lookback_days before this moment
    cutoff: str = "2019-10-29"
    # experiment design (same values as notebook 03)
    lookback_days: int = 7
    horizon_days: int = 7
    train_cutoff: str = "2019-10-08"
    val_cutoff: str = "2019-10-15"
    test_cutoff: str = "2019-10-22"
    # candidate pool
    n_pop: int = 200
    m_cat: int = 10
    n_fav_cats: int = 3
    hist_cap: int = 30
    neg_per_user: int = 60
    seed: int = 42
    xgb_params: dict = field(default_factory=default_xgb_params)

    def resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (ARTEFACT_DIR / p)

    def to_dict(self) -> dict:
        return asdict(self)


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    """Read settings from a JSON file; unknown keys are ignored, missing keys keep their defaults."""
    cfg_path = Path(path or os.environ.get("HOMEPAGE_CONFIG", ARTEFACT_DIR / "config.json"))
    settings = Settings()
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key, value in data.items():
            if hasattr(settings, key):
                setattr(settings, key, value)
    return settings
