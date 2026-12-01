from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from recsys.config import ARTEFACT_DIR, load_settings
from recsys.ranker import Ranker
from recsys.service import HomepageService, UnknownProductError
from recsys.training import load_events

WEB_DIR = ARTEFACT_DIR / "web"


class EventIn(BaseModel):
    user_id: str
    product_id: int
    event_type: Literal["view", "cart"]


def build_service() -> HomepageService:
    """Load the data sample and the trained model named in config.json."""
    settings = load_settings()
    if not settings.events_path:
        raise RuntimeError("events_path is empty in config.json. See the README for setup.")
    events = load_events(settings.resolve(settings.events_path))
    ranker = Ranker.load(settings.resolve(settings.model_path))
    return HomepageService(events, ranker, settings)


def create_app(service: HomepageService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            app.state.service = build_service()
        yield

    app = FastAPI(title="Personalised Homepage Demo", version="1.0.0", lifespan=lifespan)
    app.state.service = service

    def svc() -> HomepageService:
        if app.state.service is None:
            app.state.service = build_service()
        return app.state.service

    @app.get("/api/health")
    def health():
        s = svc()
        return {"status": "ok", "model_loaded": True, "n_products": s.n_products,
                "cutoff": str(s.cutoff.date()), "lookback_days": s.settings.lookback_days}

    @app.get("/api/customers")
    def customers():
        return {"customers": svc().demo_customers()}

    @app.get("/api/recommend")
    def recommend(user_id: str = Query(..., min_length=1),
                  mode: Literal["static", "wis", "ml", "hybrid"] = "ml",
                  k: int = Query(10, ge=1, le=50)):
        return svc().recommend(user_id, mode=mode, k=k)

    @app.post("/api/events")
    def add_event(event: EventIn):
        try:
            n = svc().add_event(event.user_id, event.product_id, event.event_type)
        except UnknownProductError:
            raise HTTPException(status_code=404, detail=f"Unknown product {event.product_id}")
        return {"user_id": event.user_id, "live_events": n}

    @app.post("/api/reset")
    def reset(user_id: str = Query(..., min_length=1)):
        svc().reset(user_id)
        return {"user_id": user_id, "live_events": 0}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")
    return app


app = create_app()
