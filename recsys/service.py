"""HomepageService: turns a customer's recent events into a ranked homepage, on request.

Live events (a visitor clicking products in the demo) are appended to the customer's history just before
the demo cut-off, so the very next request already reflects them.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import Settings
from .features import (RAW_COLUMNS, build_pool, pool_sources, prepare_history, product_table, user_tables)
from .ranker import MODES, Ranker, order_by_score

EVENT_TYPES = ("view", "cart")


def segment_of(n_events: float) -> str:
    """History group used throughout the project: none / 1-4 events / 5 or more events."""
    if n_events <= 0:
        return "new visitor"
    if n_events <= 4:
        return "light user"
    return "regular user"


def parse_user_id(user_id):
    """Customer ids in the data are integers; demo guests use text ids such as 'guest-1'."""
    text = str(user_id).strip()
    try:
        return int(text)
    except ValueError:
        return text


class UnknownProductError(KeyError):
    pass


class HomepageService:
    def __init__(self, events: pd.DataFrame, ranker: Ranker, settings: Settings):
        self.settings = settings
        self.ranker = ranker
        self.cutoff = pd.Timestamp(settings.cutoff)
        if self.cutoff.tzinfo is None:
            self.cutoff = self.cutoff.tz_localize("UTC")

        hist = prepare_history(events, self.cutoff, settings.lookback_days)
        if hist.empty:
            raise ValueError("No events in the lookback window before the cut-off: check settings.cutoff.")
        self.prod = product_table(hist)
        self.pop_top, self.cat_top = pool_sources(self.prod, settings)

        codes = hist.drop_duplicates("product_id", keep="last").set_index("product_id")["category_code"]
        self.catalogue = self.prod.set_index("product_id")[["category_id", "brand", "price_mean", "pop_rank"]].join(codes)
        self.catalogue["category_code"] = self.catalogue["category_code"].astype(object)

        # customers' raw events in the window, sorted by customer id for fast lookup
        raw = hist[RAW_COLUMNS].sort_values("user_id").reset_index(drop=True)
        self._raw = raw
        self._uids = raw["user_id"].to_numpy()
        self.live: dict = {}

    # ------------------------------------------------------------------ history
    def _base_events(self, uid) -> pd.DataFrame:
        if isinstance(uid, str):
            return self._raw.iloc[0:0]
        lo = int(np.searchsorted(self._uids, uid, side="left"))
        hi = int(np.searchsorted(self._uids, uid, side="right"))
        return self._raw.iloc[lo:hi]

    def _live_frame(self, uid) -> pd.DataFrame:
        rows = self.live.get(uid, [])
        if not rows:
            return pd.DataFrame(columns=RAW_COLUMNS)
        return pd.DataFrame(rows, columns=RAW_COLUMNS)

    def user_events(self, uid) -> pd.DataFrame:
        base, live = self._base_events(uid), self._live_frame(uid)
        if live.empty:
            return base
        out = pd.concat([base, live], ignore_index=True)
        out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
        return out

    # ------------------------------------------------------------------ live events
    def add_event(self, user_id, product_id: int, event_type: str) -> int:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"event_type must be one of {EVENT_TYPES}")
        uid = parse_user_id(user_id)
        pid = int(product_id)
        if pid not in self.catalogue.index:
            raise UnknownProductError(pid)
        info = self.catalogue.loc[pid]
        rows = self.live.setdefault(uid, [])
        stamp = self.cutoff - pd.Timedelta(hours=1) + pd.Timedelta(seconds=len(rows))
        rows.append({"event_time": stamp, "event_type": event_type, "product_id": pid,
                     "category_id": info["category_id"], "category_code": info["category_code"],
                     "brand": info["brand"], "price": float(info["price_mean"]), "user_id": uid,
                     "user_session": f"live-{uid}"})
        return len(rows)

    def reset(self, user_id) -> None:
        self.live.pop(parse_user_id(user_id), None)

    # ------------------------------------------------------------------ recommendations
    def pool_for(self, user_id) -> pd.DataFrame:
        """Candidate pool and features for one customer (identical code path to batch training)."""
        uid = parse_user_id(user_id)
        hist = prepare_history(self.user_events(uid), self.cutoff, self.settings.lookback_days)
        pair, user, ucat, ubrand = user_tables(hist)
        return build_pool(self.prod, self.pop_top, self.cat_top, pair, user, ucat, ubrand, [uid], self.settings)

    def recommend(self, user_id, mode: str = "ml", k: int = 10) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t0 = time.perf_counter()
        pool = self.pool_for(user_id)
        scores = self.ranker.score(pool, mode)
        order = order_by_score(pool, scores)[:k]
        n_events = float(pool["user_events"].iloc[0])
        items = []
        for rank, idx in enumerate(order, start=1):
            row = pool.iloc[idx]
            pid = int(row["product_id"])
            info = self.catalogue.loc[pid]
            items.append({
                "rank": rank,
                "product_id": pid,
                "score": float(scores[idx]),
                "category_id": str(info["category_id"]),
                "category_code": None if pd.isna(info["category_code"]) else str(info["category_code"]),
                "brand": str(info["brand"]),
                "price": round(float(info["price_mean"]), 2),
                "n_views": int(row["n_views"]),
                "n_carts": int(row["n_carts"]),
                "reasons": self._reasons(row, mode),
            })
        return {
            "user_id": str(user_id),
            "mode": mode,
            "k": k,
            "segment": segment_of(n_events),
            "history_events": int(n_events),
            "pool_size": int(len(pool)),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "items": items,
        }

    @staticmethod
    def _reasons(row, mode: str) -> list[str]:
        if mode == "static":
            return ["Popular this week"]
        reasons = []
        if row["n_carts"] > 0:
            reasons.append("You added this to your cart")
        elif row["n_views"] > 0:
            times = int(row["n_views"])
            reasons.append("You viewed this" if times == 1 else f"You viewed this {times} times")
        if row["in_cat"] == 1 and row["in_hist"] == 0:
            reasons.append("Popular in a category you browse")
        if row["in_pop"] == 1:
            reasons.append("Popular this week")
        return reasons or ["Suggested for you"]

    # ------------------------------------------------------------------ demo customers
    def demo_customers(self, seed: int = 7) -> list[dict]:
        """A guest (new visitor) plus a few example customers with light and regular histories."""
        counts = pd.Series(self._uids).value_counts()
        rng = np.random.default_rng(seed)
        out = [{"id": "guest-1", "label": "Guest (new visitor, no history)", "segment": "new visitor", "events": 0}]
        for label, lo, hi, n in (("Light user", 2, 4, 2), ("Regular user", 8, 25, 2)):
            pool_ids = counts[(counts >= lo) & (counts <= hi)].index.to_numpy()
            if len(pool_ids) == 0:
                continue
            for j, uid in enumerate(rng.choice(pool_ids, size=min(n, len(pool_ids)), replace=False), start=1):
                out.append({"id": str(uid), "label": f"{label} {j} (customer {uid})",
                            "segment": segment_of(counts[uid]), "events": int(counts[uid])})
        return out

    @property
    def n_products(self) -> int:
        return int(len(self.prod))
