"""Shared test fixtures: a small synthetic copy of the REES46 event schema and a tiny trained model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.config import Settings
from recsys.ranker import Ranker
from recsys.service import HomepageService
from recsys.training import train_model


def make_events(n_users: int = 900, n_products: int = 350, n_categories: int = 25, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prod_cat = rng.integers(1, n_categories + 1, n_products)
    prod_price = np.round(rng.lognormal(4, 1, n_products), 2)
    prod_brand = rng.choice([f"brand{i}" for i in range(30)] + [None], n_products)
    start = pd.Timestamp("2019-10-01", tz="UTC")
    rows = []
    for u in range(n_users):
        uid = 10_000_000 + u * 7919
        favs = rng.choice(n_categories, 2, replace=False) + 1
        for day in rng.choice(31, int(rng.integers(2, 14)), replace=False):
            session = f"s{uid}_{day}"
            for _ in range(int(rng.integers(1, 6))):
                pool = np.where(np.isin(prod_cat, favs))[0] if rng.random() < 0.7 else np.arange(n_products)
                p = int(rng.choice(pool))
                t = start + pd.Timedelta(days=int(day), seconds=int(rng.integers(0, 86000)))
                for _ in range(int(rng.integers(1, 4))):
                    rows.append((t, "view", p, uid, session)); t += pd.Timedelta(seconds=30)
                if rng.random() < 0.15:
                    rows.append((t, "cart", p, uid, session)); t += pd.Timedelta(seconds=60)
                    if rng.random() < 0.5:
                        rows.append((t, "purchase", p, uid, session))
    df = pd.DataFrame(rows, columns=["event_time", "event_type", "product_id", "user_id", "user_session"])
    df["category_id"] = prod_cat[df["product_id"]]
    df["category_code"] = np.where(df["category_id"] % 3 == 0, None, "cat.sub" + df["category_id"].astype(str))
    df["brand"] = pd.Series(prod_brand[df["product_id"]]).fillna("unknown").to_numpy()
    df["price"] = prod_price[df["product_id"]]
    df["product_id"] = df["product_id"] + 1000
    return df.sort_values("event_time").reset_index(drop=True)


@pytest.fixture(scope="session")
def events():
    return make_events()


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    xgb_params = {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.8,
                  "colsample_bytree": 0.8, "eval_metric": "aucpr", "early_stopping_rounds": 10, "tree_method": "hist"}
    return Settings(cutoff="2019-10-29", n_pop=40, m_cat=5, hist_cap=15, model_path=str(model_dir / "xgb.json"),
                    xgb_params=xgb_params)


@pytest.fixture(scope="session")
def trained(events, settings):
    model, meta = train_model(events, settings, verbose=False)
    return model, meta


@pytest.fixture(scope="session")
def ranker(trained):
    return Ranker(trained[0])


@pytest.fixture()
def service(events, ranker, settings):
    return HomepageService(events, ranker, settings)
