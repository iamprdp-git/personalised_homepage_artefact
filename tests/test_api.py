import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app


@pytest.fixture()
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["n_products"] > 0


def test_customers_include_guest(client):
    customers = client.get("/api/customers").json()["customers"]
    assert customers[0]["id"] == "guest-1"
    assert any(c["segment"] == "regular user" for c in customers)


def test_recommend_returns_k_ranked_items(client):
    body = client.get("/api/recommend", params={"user_id": "guest-1", "mode": "ml", "k": 6}).json()
    assert len(body["items"]) == 6
    assert [i["rank"] for i in body["items"]] == [1, 2, 3, 4, 5, 6]
    assert body["segment"] == "new visitor"


@pytest.mark.parametrize("params", [{"user_id": "guest-1", "mode": "magic"},
                                    {"user_id": "guest-1", "k": 0},
                                    {"user_id": "guest-1", "k": 500}])
def test_invalid_requests_are_rejected(client, params):
    assert client.get("/api/recommend", params=params).status_code == 422


def test_live_events_personalise_a_new_visitor(client):
    before = client.get("/api/recommend", params={"user_id": "guest-9", "mode": "ml", "k": 10}).json()
    target = before["items"][-1]["product_id"]
    for _ in range(3):
        assert client.post("/api/events", json={"user_id": "guest-9", "product_id": target, "event_type": "view"}).status_code == 200
    client.post("/api/events", json={"user_id": "guest-9", "product_id": target, "event_type": "cart"})
    after = client.get("/api/recommend", params={"user_id": "guest-9", "mode": "wis", "k": 10}).json()
    assert after["segment"] == "light user"
    assert after["items"][0]["product_id"] == target             # WIS puts the carted product first
    assert any("cart" in r for r in after["items"][0]["reasons"])


def test_reset_clears_live_events(client):
    client.post("/api/events", json={"user_id": "guest-5", "product_id": client.get("/api/recommend", params={"user_id": "guest-5"}).json()["items"][0]["product_id"], "event_type": "view"})
    assert client.get("/api/recommend", params={"user_id": "guest-5"}).json()["history_events"] == 1
    client.post("/api/reset", params={"user_id": "guest-5"})
    assert client.get("/api/recommend", params={"user_id": "guest-5"}).json()["history_events"] == 0


def test_unknown_product_and_bad_event_type(client):
    assert client.post("/api/events", json={"user_id": "g", "product_id": 1, "event_type": "view"}).status_code == 404
    pid = client.get("/api/recommend", params={"user_id": "g"}).json()["items"][0]["product_id"]
    assert client.post("/api/events", json={"user_id": "g", "product_id": pid, "event_type": "purchase"}).status_code == 422


def test_homepage_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Personalised Homepage" in page.text
    assert client.get("/app.js").status_code == 200


def test_response_time_is_interactive(client):
    ids = [c["id"] for c in client.get("/api/customers").json()["customers"]]
    times = []
    for i in range(60):
        t0 = time.perf_counter()
        assert client.get("/api/recommend", params={"user_id": ids[i % len(ids)], "mode": "ml", "k": 8}).status_code == 200
        times.append((time.perf_counter() - t0) * 1000)
    assert np.percentile(times, 95) < 1000       # generous limit; typical latency is a few tens of milliseconds
