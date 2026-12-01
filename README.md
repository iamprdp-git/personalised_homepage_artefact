# Personalised Homepage Demo

A small recommender system for an online shop. It replaces the static "same products for everyone" homepage with a
personalised one. A two-stage pipeline builds a candidate pool for each visitor (popular products, the visitor's own
recent products, popular products in their favourite categories) and ranks it with an XGBoost model trained on the
REES46 e-commerce behaviour data (October 2019). Static popularity, rule-based Weighted Interaction Scoring (WIS) and a
hybrid policy are included for comparison. A web page shows the static and personalised homepages side by side and
re-ranks live when you click products.

## Folder layout

recsys/       core package: features, ranking, training, evaluation, service
api/          FastAPI application (JSON API and static web server)
web/          front end (plain HTML, CSS, JavaScript; no build step)
tests/        automated tests (pytest) and an optional browser-style UI test
models/       trained model (xgb_homepage.json)
config.json   settings (paths, dates, candidate pool sizes)

## Setup

Python 3.10 or newer.

bash
pip install -r requirements.txt


The data is not included (it is large). Download `2019-Oct.csv` from Kaggle
(https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store), build the 10% user
sample with the project notebooks (it is saved as a parquet file), and set `events_path` in `config.json`.

## Train, evaluate, run

Run these from the artefact folder.

bash
python -m recsys.train        # trains the XGBoost ranker and writes models/xgb_homepage.json
python -m recsys.evaluate     # offline test-week metrics for static / WIS / ML / hybrid
uvicorn api.main:app --port 8000


Open http://127.0.0.1:8000 in a browser. API documentation is at http://127.0.0.1:8000/docs.

## API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | service status, number of products, demo date |
| `GET /api/customers` | demo customers (guest, light users, regular users) |
| `GET /api/recommend?user_id=...&mode=static\|wis\|ml\|hybrid&k=10` | ranked products with scores and reasons |
| `POST /api/events` | record a live `view` or `cart` event for a customer |
| `POST /api/reset?user_id=...` | clear a customer's live events |

## Tests

bash
python -m pytest -q

The tests use a small synthetic dataset and train a tiny model, so they need no real data. They cover feature
leakage, equality of the batch and live feature code, ranking modes, training, evaluation, the API and response time.
`tests/ui/` holds an optional browser-style test (see its README).

## Limitations

- The data has no product names or images, so products appear by category, brand and price.
- Results are offline, on historical data, for one month and one shop. They do not show what a live shop would see.
- Live events are kept in memory and are lost when the server restarts.
- The model was trained on 7-day windows. Live clicks are treated as the most recent history, which is a demonstration, not a validated result.
