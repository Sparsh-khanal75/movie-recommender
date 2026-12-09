"""The trained recommender behind the API: recommendations, explanations, search."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import MODEL_PARAMS
from .data import MovieLens
from .features import Catalog, content_features, fold_in, interaction_matrix
from .metrics import top_k
from .models import EASE, ContentBased, Hybrid, ItemKNN, Popularity, PureSVD, standardise

log = logging.getLogger(__name__)

# Fallback if reports/metrics.json is missing; the report holds the tuned values.
DEFAULT_WEIGHTS = {"popularity": 0.1, "svd": 0.1, "ease": 0.8}
# Share of metadata similarity in "similar movies" (picked by inspecting results).
SIMILAR_CONTENT_WEIGHT = 0.5
REPORT_PATH = Path(
    os.environ.get(
        "CINEMATCH_REPORT_PATH",
        Path(__file__).resolve().parent.parent / "reports" / "metrics.json",
    )
)


def tuned_weights(report_path: Path = REPORT_PATH) -> dict[str, float]:
    try:
        weights = json.loads(report_path.read_text())["hybrid_weights"]
    except (OSError, KeyError, ValueError):
        return dict(DEFAULT_WEIGHTS)
    return {str(k): float(v) for k, v in weights.items()}


class UnknownUserError(KeyError):
    pass


class UnknownMovieError(KeyError):
    pass


@dataclass
class Recommendation:
    movie_id: int
    title: str
    genres: list[str]
    year: int | None
    imdb_url: str | None
    score: float
    because: str | None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class RecommenderService:
    """Fits the hybrid on every rating and answers queries in memory."""

    def __init__(self, ml: MovieLens, weights: dict[str, float] | None = None):
        started = time.perf_counter()
        self.catalog = Catalog(ml.movies)
        users = np.sort(ml.ratings["userId"].unique())
        self.user_index = {int(u): i for i, u in enumerate(users)}
        self.X = interaction_matrix(ml.ratings, self.user_index, self.catalog)
        self.item_features = content_features(self.catalog, ml.tags)

        self.ease = EASE(**MODEL_PARAMS["ease"])
        models = {
            "popularity": Popularity(),
            "content": ContentBased(self.item_features),
            "itemknn": ItemKNN(**MODEL_PARAMS["itemknn"]),
            "svd": PureSVD(**MODEL_PARAMS["svd"]),
            "ease": self.ease,
        }
        self.weights = weights or tuned_weights()
        self.hybrid = Hybrid(models, self.weights).fit(self.X)
        if "ease" not in self.weights:  # explanations rely on the EASE weights
            self.ease.fit(self.X)
        self._ease_pos = {int(i): p for p, i in enumerate(self.ease.active_)}

        movies = self.catalog.movies
        self._titles = movies["display_title"].tolist()
        self._search_keys = movies["display_title"].str.lower().tolist()
        self._genres = [g.split("|") if g != "(no genres listed)" else [] for g in movies["genres"]]
        self._years = [_optional_int(y) for y in movies["year"]]
        imdb = movies["imdbId"] if "imdbId" in movies.columns else [None] * len(movies)
        self._imdb = [_optional_int(v) for v in imdb]
        self._popularity = np.asarray(self.X.sum(axis=0)).ravel()
        self.fit_seconds = round(time.perf_counter() - started, 2)
        log.info("recommender trained in %.1fs", self.fit_seconds)

    # ----- public API -------------------------------------------------------

    @property
    def n_users(self) -> int:
        return len(self.user_index)

    @property
    def n_movies(self) -> int:
        return self.catalog.n_items

    def recommend_for_user(self, user_id: int, k: int = 10) -> list[Recommendation]:
        if user_id not in self.user_index:
            raise UnknownUserError(user_id)
        history = self.X[self.user_index[user_id]]
        return self._recommend(history, k)

    def recommend_for_liked(self, movie_ids: list[int], k: int = 10) -> list[Recommendation]:
        unknown = [m for m in movie_ids if m not in self.catalog.item_index]
        if unknown:
            raise UnknownMovieError(unknown[0])
        return self._recommend(fold_in(movie_ids, self.catalog), k)

    def similar(self, movie_id: int, k: int = 10) -> list[Recommendation]:
        """Movies like ``movie_id``.

        Blends "people who watched this also watched" (the hybrid, folded in
        from this one film) with metadata similarity. Rare or unrated films
        have no reliable co-viewing signal, so they use metadata alone.
        """
        if movie_id not in self.catalog.item_index:
            raise UnknownMovieError(movie_id)
        idx = self.catalog.item_index[movie_id]
        content = (self.item_features @ self.item_features[idx].T).toarray().T
        if idx in self._ease_pos:
            collaborative = standardise(self.hybrid.score(fold_in([movie_id], self.catalog)))
            w = SIMILAR_CONTENT_WEIGHT
            scores = ((1 - w) * collaborative + w * standardise(content))[0]
        else:
            # Break metadata ties in favour of films more people have seen.
            scores = content[0] + 1e-6 * np.log1p(self._popularity)
        scores[idx] = -np.inf
        best = top_k(scores[None, :], k)[0]
        return [self._make(int(i), float(scores[i]), None) for i in best]

    def search(self, query: str, limit: int = 10) -> list[dict]:
        needle = " ".join(query.lower().split())
        if not needle:
            return []
        matches = [i for i, key in enumerate(self._search_keys) if needle in key]
        # Exact-prefix matches first, then by how many people rated the film.
        matches.sort(
            key=lambda i: (not self._search_keys[i].startswith(needle), -self._popularity[i])
        )
        return [self._make(i, 0.0, None).to_dict() for i in matches[:limit]]

    # ----- internals ----------------------------------------------------------

    def _recommend(self, history: sp.csr_matrix, k: int) -> list[Recommendation]:
        scores = self.hybrid.score(history)
        best = top_k(scores, k, exclude=history)[0]
        seen = history.indices
        return [self._make(int(i), float(scores[0, i]), self._because(int(i), seen)) for i in best]

    def _because(self, item: int, seen: np.ndarray) -> str | None:
        """The watched film that contributed most to this recommendation.

        Read straight from the EASE item-to-item weights, so it is the
        model's actual reason rather than a guess made afterwards. Falls
        back to metadata similarity for films outside the EASE vocabulary.
        """
        if len(seen) == 0:
            return None
        target = self._ease_pos.get(item)
        seen_pos = [(s, self._ease_pos[s]) for s in seen if s in self._ease_pos]
        if target is not None and seen_pos:
            contrib = self.ease.weights_[[p for _, p in seen_pos], target]
            best = int(np.argmax(contrib))
            if contrib[best] > 0:
                return self._titles[seen_pos[best][0]]
        sims = (self.item_features[seen] @ self.item_features[item].T).toarray().ravel()
        if sims.max(initial=0.0) <= 0:
            return None
        return self._titles[int(seen[int(np.argmax(sims))])]

    def _make(self, idx: int, score: float, because: str | None) -> Recommendation:
        imdb = self._imdb[idx]
        return Recommendation(
            movie_id=int(self.catalog.item_ids[idx]),
            title=self._titles[idx],
            genres=self._genres[idx],
            year=self._years[idx],
            imdb_url=f"https://www.imdb.com/title/tt{imdb:07d}/" if imdb is not None else None,
            score=round(score, 4),
            because=because,
        )


def _optional_int(value) -> int | None:
    return None if value is None or pd.isna(value) else int(value)
