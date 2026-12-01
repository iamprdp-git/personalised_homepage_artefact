import numpy as np

from recsys.metrics import ndcg_at_k
from recsys.ranker import order_by_score


def test_static_homepage_is_identical_for_everyone(service):
    users = [c["id"] for c in service.demo_customers()]
    lists = [[i["product_id"] for i in service.recommend(u, "static", 10)["items"]] for u in users]
    assert all(lst == lists[0] for lst in lists)


def test_wis_puts_the_customers_own_products_first(service):
    uid = service.demo_customers()[-1]["id"]
    items = service.recommend(uid, "wis", 5)["items"]
    assert items[0]["n_views"] + items[0]["n_carts"] > 0


def test_hybrid_uses_popularity_for_new_and_ml_for_returning(service):
    guest = service.recommend("guest-1", "hybrid", 10)["items"]
    static = service.recommend("guest-1", "static", 10)["items"]
    assert [i["product_id"] for i in guest] == [i["product_id"] for i in static]
    uid = service.demo_customers()[-1]["id"]
    hybrid = service.recommend(uid, "hybrid", 10)["items"]
    ml = service.recommend(uid, "ml", 10)["items"]
    assert [i["product_id"] for i in hybrid] == [i["product_id"] for i in ml]


def test_ml_scores_are_probabilities_sorted_descending(service):
    items = service.recommend(service.demo_customers()[-1]["id"], "ml", 20)["items"]
    scores = [i["score"] for i in items]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_ordering_is_deterministic_on_ties(service):
    pool = service.pool_for("guest-1")
    scores = np.ones(len(pool))
    first = order_by_score(pool, scores)
    assert (first == order_by_score(pool, scores)).all()
    assert pool["product_id"].to_numpy()[first].tolist() == sorted(pool["product_id"].tolist())


def test_ndcg_worked_example():
    # bought items at ranks 2 and 4 of 5: DCG = 1/log2(3) + 1/log2(5), IDCG = 1 + 1/log2(3)
    assert abs(ndcg_at_k([0, 1, 0, 1, 0], 5) - 0.6509) < 1e-3
    assert ndcg_at_k([1, 0, 0], 3) == 1.0
    assert ndcg_at_k([0, 0, 0], 3) == 0.0
