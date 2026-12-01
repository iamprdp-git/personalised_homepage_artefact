import numpy as np
import pandas as pd

from recsys.features import (FEATURES, build_pool, pool_sources, prepare_history, product_table, user_tables)


def _cutoff(settings):
    return pd.Timestamp(settings.cutoff).tz_localize("UTC") if pd.Timestamp(settings.cutoff).tzinfo is None else pd.Timestamp(settings.cutoff)


def test_no_future_information_in_features(events, settings):
    """Deleting every event at or after the cut-off must not change any feature table."""
    cutoff = _cutoff(settings)
    full = prepare_history(events, cutoff, settings.lookback_days)
    trunc = prepare_history(events[events["event_time"] < cutoff], cutoff, settings.lookback_days)
    pd.testing.assert_frame_equal(product_table(full).reset_index(drop=True), product_table(trunc).reset_index(drop=True))
    for a, b in zip(user_tables(full), user_tables(trunc)):
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_history_window_boundaries(events, settings):
    cutoff = _cutoff(settings)
    hist = prepare_history(events, cutoff, settings.lookback_days)
    assert hist["event_time"].max() < cutoff
    assert hist["event_time"].min() >= cutoff - pd.Timedelta(days=settings.lookback_days)


def test_new_visitor_has_only_popular_candidates(service, settings):
    pool = service.pool_for("guest-test")
    assert len(pool) == settings.n_pop
    assert (pool["has_history"] == 0).all()
    assert (pool["in_pop"] == 1).all() and (pool["in_hist"] == 0).all()
    assert (pool[["n_views", "n_carts", "user_events"]] == 0).all().all()


def test_returning_customer_gets_own_history_and_finite_features(service):
    uid = service.demo_customers()[-1]["id"]            # a regular user
    pool = service.pool_for(uid)
    assert pool["has_history"].eq(1).all()
    assert pool["in_hist"].sum() > 0
    assert np.isfinite(pool[FEATURES].to_numpy(dtype="float64")).all()


def test_online_pool_matches_batch_pool(events, service, settings):
    """The live service and the batch training code must produce identical features."""
    cutoff = _cutoff(settings)
    hist = prepare_history(events, cutoff, settings.lookback_days)
    prod = product_table(hist)
    pair, user, ucat, ubrand = user_tables(hist)
    pop_top, cat_top = pool_sources(prod, settings)
    users = pd.Series(hist["user_id"].unique()).sample(12, random_state=1).tolist()
    batch = build_pool(prod, pop_top, cat_top, pair, user, ucat, ubrand, users, settings)
    for uid in users:
        online = service.pool_for(uid).sort_values("product_id").reset_index(drop=True)
        expected = batch[batch["user_id"] == uid].sort_values("product_id").reset_index(drop=True)
        assert online["product_id"].tolist() == expected["product_id"].tolist()
        np.testing.assert_allclose(online[FEATURES].to_numpy(dtype="float64"),
                                   expected[FEATURES].to_numpy(dtype="float64"), rtol=1e-5, atol=1e-6)
