"""Feature engineering and candidate generation for the personalised homepage.

The same functions are used for batch training / evaluation and for live serving, so the model sees
identical features in both places. Only events BEFORE the cut-off are ever used (no future information).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Settings

FEATURES = [
    # product popularity / trend
    "prod_views", "prod_carts", "prod_purchases", "prod_users", "prod_conv", "price_mean",
    "prod_views_l2", "prod_carts_l2", "prod_purchases_l2", "pop_rank",
    # customer-product behaviour
    "n_views", "n_carts", "n_purchases_prior", "n_sessions", "views_last1", "views_last3", "carts_last3",
    "first_age", "last_age", "cart_view_ratio", "share_of_user_events",
    # customer
    "user_events", "user_views", "user_carts", "user_purchases", "user_sessions", "user_products",
    "user_last_age", "has_history",
    # personal affinity
    "user_cat_events", "user_cat_carts", "user_cat_purchases", "cat_share", "user_brand_events", "price_ratio",
    # candidate source
    "in_pop", "in_hist", "in_cat",
]

RAW_COLUMNS = ["event_time", "event_type", "product_id", "category_id", "category_code",
               "brand", "price", "user_id", "user_session"]

PAIR_COLS = ["user_id", "product_id", "n_views", "n_carts", "n_purchases_prior", "n_sessions", "first_age",
             "last_age", "views_last1", "views_last3", "carts_last3"]
USER_COLS = ["user_id", "user_events", "user_views", "user_carts", "user_purchases", "user_sessions",
             "user_products", "user_avg_price", "user_last_age"]
UCAT_COLS = ["user_id", "category_id", "user_cat_events", "user_cat_carts", "user_cat_purchases"]
UBRAND_COLS = ["user_id", "brand", "user_brand_events"]


def prepare_history(events: pd.DataFrame, cutoff: pd.Timestamp, lookback_days: int) -> pd.DataFrame:
    """Keep only events in [cutoff - lookback, cutoff) and add indicator columns and the age in days."""
    start = cutoff - pd.Timedelta(days=lookback_days)
    t = events["event_time"]
    hist = events.loc[(t >= start) & (t < cutoff)].copy()
    if hist.empty:
        return hist
    assert hist["event_time"].max() < cutoff, "LEAKAGE: history contains events at or after the cut-off"
    hist["is_view"] = (hist["event_type"] == "view").astype("int32")
    hist["is_cart"] = (hist["event_type"] == "cart").astype("int32")
    hist["is_purchase"] = (hist["event_type"] == "purchase").astype("int32")
    hist["age_days"] = (cutoff - hist["event_time"]).dt.total_seconds() / 86400
    recent2 = hist["age_days"] <= 2
    hist["view_l1"] = hist["is_view"] * (hist["age_days"] <= 1)
    hist["view_l3"] = hist["is_view"] * (hist["age_days"] <= 3)
    hist["cart_l3"] = hist["is_cart"] * (hist["age_days"] <= 3)
    hist["view_l2"] = hist["is_view"] * recent2
    hist["cart_l2"] = hist["is_cart"] * recent2
    hist["pur_l2"] = hist["is_purchase"] * recent2
    return hist


def product_table(hist: pd.DataFrame) -> pd.DataFrame:
    """Global product popularity and trend features (computed once from all customers)."""
    prod = hist.groupby("product_id").agg(
        prod_views=("is_view", "sum"), prod_carts=("is_cart", "sum"), prod_purchases=("is_purchase", "sum"),
        prod_users=("user_id", "nunique"), prod_views_l2=("view_l2", "sum"), prod_carts_l2=("cart_l2", "sum"),
        prod_purchases_l2=("pur_l2", "sum"), price_mean=("price", "mean"),
        category_id=("category_id", "first"), brand=("brand", "first"),
    ).reset_index()
    prod["pop_score"] = prod["prod_views"] + 5 * prod["prod_carts"] + 10 * prod["prod_purchases"]
    prod["prod_conv"] = prod["prod_purchases"] / (prod["prod_views"] + 1)
    prod["pop_rank"] = prod["pop_score"].rank(ascending=False, method="min")
    return prod


def user_tables(hist: pd.DataFrame):
    """Customer-product, customer, customer-category and customer-brand tables for the customers in hist."""
    if hist.empty:
        return (pd.DataFrame(columns=PAIR_COLS), pd.DataFrame(columns=USER_COLS),
                pd.DataFrame(columns=UCAT_COLS), pd.DataFrame(columns=UBRAND_COLS))
    pair = hist.groupby(["user_id", "product_id"]).agg(
        n_views=("is_view", "sum"), n_carts=("is_cart", "sum"), n_purchases_prior=("is_purchase", "sum"),
        n_sessions=("user_session", "nunique"), first_age=("age_days", "max"), last_age=("age_days", "min"),
        views_last1=("view_l1", "sum"), views_last3=("view_l3", "sum"), carts_last3=("cart_l3", "sum"),
    ).reset_index()
    user = hist.groupby("user_id").agg(
        user_events=("is_view", "size"), user_views=("is_view", "sum"), user_carts=("is_cart", "sum"),
        user_purchases=("is_purchase", "sum"), user_sessions=("user_session", "nunique"),
        user_products=("product_id", "nunique"), user_avg_price=("price", "mean"), user_last_age=("age_days", "min"),
    ).reset_index()
    ucat = hist.groupby(["user_id", "category_id"]).agg(
        user_cat_events=("is_view", "size"), user_cat_carts=("is_cart", "sum"), user_cat_purchases=("is_purchase", "sum"),
    ).reset_index()
    ubrand = (hist[hist["brand"] != "unknown"].groupby(["user_id", "brand"]).size()
              .rename("user_brand_events").reset_index())
    return pair, user, ucat, ubrand


def pool_sources(prod: pd.DataFrame, cfg: Settings):
    """Customer-independent candidate sources: the most popular products and the top products per category."""
    pop_top = prod.nlargest(cfg.n_pop, "pop_score")["product_id"].to_numpy()
    cat_top = (prod.sort_values("pop_score", ascending=False).groupby("category_id")
               .head(cfg.m_cat)[["category_id", "product_id"]])
    return pop_top, cat_top


def _left_merge(left: pd.DataFrame, right: pd.DataFrame, on: list) -> pd.DataFrame:
    """Left merge that also works when right is empty (e.g. a brand-new visitor with no history)."""
    if right.empty:
        out = left.copy()
        for col in right.columns:
            if col not in on:
                out[col] = np.nan
        return out
    return left.merge(right, on=on, how="left")


def build_pool(prod, pop_top, cat_top, pair, user, ucat, ubrand, user_ids, cfg: Settings) -> pd.DataFrame:
    """Stage 1 (candidate pool) and feature table for the given customers.

    Sources: (a) currently popular products, (b) the customer's own recent products,
    (c) popular products in the customer's favourite categories.
    """
    users = np.asarray(list(user_ids))
    parts = [pd.DataFrame({"user_id": np.repeat(users, len(pop_top)), "product_id": np.tile(pop_top, len(users))})
             .assign(in_pop=1, in_hist=0, in_cat=0)]

    pw = pair[pair["user_id"].isin(users)]
    if not pw.empty:
        pw = pw.assign(wis=pw["n_views"] + 5 * pw["n_carts"] + 10 * pw["n_purchases_prior"])
        pw = pw.sort_values(["user_id", "wis"], ascending=[True, False]).groupby("user_id").head(cfg.hist_cap)
        parts.append(pw[["user_id", "product_id"]].assign(in_pop=0, in_hist=1, in_cat=0))

    uc = ucat[ucat["user_id"].isin(users)]
    if not uc.empty:
        fav = (uc.sort_values(["user_id", "user_cat_events"], ascending=[True, False])
                 .groupby("user_id").head(cfg.n_fav_cats)[["user_id", "category_id"]])
        cat_pairs = fav.merge(cat_top, on="category_id")[["user_id", "product_id"]]
        if not cat_pairs.empty:
            parts.append(cat_pairs.assign(in_pop=0, in_hist=0, in_cat=1))

    pool = (pd.concat(parts, ignore_index=True)
              .groupby(["user_id", "product_id"], as_index=False)[["in_pop", "in_hist", "in_cat"]].max())

    pool = pool.merge(prod, on="product_id", how="left")
    pool = _left_merge(pool, pair, ["user_id", "product_id"])
    pool = _left_merge(pool, user, ["user_id"])
    pool = _left_merge(pool, ucat, ["user_id", "category_id"])
    pool = _left_merge(pool, ubrand, ["user_id", "brand"])

    zero_cols = ["n_views", "n_carts", "n_purchases_prior", "n_sessions", "views_last1", "views_last3", "carts_last3",
                 "user_events", "user_views", "user_carts", "user_purchases", "user_sessions", "user_products",
                 "user_cat_events", "user_cat_carts", "user_cat_purchases", "user_brand_events"]
    pool[zero_cols] = pool[zero_cols].astype("float64").fillna(0)
    for col in ("first_age", "last_age", "user_last_age"):
        pool[col] = pool[col].astype("float64").fillna(cfg.lookback_days + 1)
    ue = pool["user_events"].replace(0, np.nan)
    pool["has_history"] = (pool["user_events"] > 0).astype(int)
    pool["share_of_user_events"] = ((pool["n_views"] + pool["n_carts"] + pool["n_purchases_prior"]) / ue).fillna(0)
    pool["cart_view_ratio"] = pool["n_carts"] / (pool["n_views"] + 1)
    pool["cat_share"] = (pool["user_cat_events"] / ue).fillna(0)
    uap = pd.to_numeric(pool["user_avg_price"], errors="coerce").replace(0, np.nan)
    pool["price_ratio"] = (pool["price_mean"] / uap).fillna(1.0)
    pool[FEATURES] = pool[FEATURES].astype("float32")
    return pool[["user_id", "product_id", "pop_score"] + FEATURES].copy()
