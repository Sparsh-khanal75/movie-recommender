"""HTTP API and web page.

uvicorn cinematch.api:app --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .data import DEFAULT_DATA_DIR, load
from .service import RecommenderService, UnknownMovieError, UnknownUserError

STATIC_DIR = Path(__file__).parent / "static"
MAX_K = 50
DOCS_PATHS = {"/docs", "/docs/oauth2-redirect", "/redoc"}

log = logging.getLogger("cinematch")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


class MovieOut(BaseModel):
    movie_id: int
    title: str
    genres: list[str]
    year: int | None
    imdb_url: str | None
    score: float
    because: str | None = Field(None, description="The watched film that drove this pick")


class LikedRequest(BaseModel):
    liked_movie_ids: list[int] = Field(..., min_length=1, max_length=100)
    k: int = Field(10, ge=1, le=MAX_K)


def create_app(service: RecommenderService | None = None) -> FastAPI:
    """Build the app. Tests pass a ready service; production trains one at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            log.info("training recommender from %s", DEFAULT_DATA_DIR)
            app.state.service = RecommenderService(load(DEFAULT_DATA_DIR))
        yield

    app = FastAPI(
        title="CineMatch",
        version=__version__,
        description="Hybrid movie recommender trained on MovieLens.",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        headers = dict(SECURITY_HEADERS)
        if request.url.path in DOCS_PATHS:
            # Swagger UI needs its CDN assets and inline script; skip CSP only there.
            headers.pop("Content-Security-Policy")
        response.headers.update(headers)
        return response

    def svc() -> RecommenderService:
        return app.state.service

    @app.get("/health")
    def health() -> dict:
        s = svc()
        return {"status": "ok", "movies": s.n_movies, "users": s.n_users, "weights": s.weights}

    @app.get("/movies/search", response_model=list[MovieOut])
    def search(
        q: str = Query(..., min_length=1, max_length=100),
        limit: int = Query(10, ge=1, le=MAX_K),
    ):
        return svc().search(q, limit)

    @app.get("/movies/{movie_id}/similar", response_model=list[MovieOut])
    def similar(movie_id: int = PathParam(..., ge=1), k: int = Query(10, ge=1, le=MAX_K)):
        try:
            return [r.to_dict() for r in svc().similar(movie_id, k)]
        except UnknownMovieError:
            raise HTTPException(404, f"movie {movie_id} not found") from None

    @app.get("/users/{user_id}/recommendations", response_model=list[MovieOut])
    def for_user(user_id: int = PathParam(..., ge=1), k: int = Query(10, ge=1, le=MAX_K)):
        try:
            return [r.to_dict() for r in svc().recommend_for_user(user_id, k)]
        except UnknownUserError:
            raise HTTPException(404, f"user {user_id} not found") from None

    @app.post("/recommendations", response_model=list[MovieOut])
    def for_liked(body: LikedRequest):
        try:
            return [r.to_dict() for r in svc().recommend_for_liked(body.liked_movie_ids, body.k)]
        except UnknownMovieError as exc:
            raise HTTPException(404, f"movie {exc.args[0]} not found") from None

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
