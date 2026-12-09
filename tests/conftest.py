"""A small synthetic MovieLens with two clear taste groups.

Movies 1-20 are action films and 21-40 romances. Each user mostly watches
one group, so a working recommender should suggest more of the same.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cinematch.data import MovieLens, display_title

N_USERS = 60
ACTION = list(range(1, 21))
ROMANCE = list(range(21, 41))
UNRATED = 41  # in the catalogue, never rated


def make_movielens(seed: int = 0) -> MovieLens:
    rng = np.random.default_rng(seed)
    movies = pd.DataFrame(
        {
            "movieId": ACTION + ROMANCE + [UNRATED],
            "title": [f"Action Film {i} (199{i % 10})" for i in ACTION]
            + [f"Love Story {i}, The (200{i % 10})" for i in ROMANCE]
            + ["Quiet Romance (2001)"],
            "genres": ["Action|Thriller"] * 20 + ["Romance|Drama"] * 20 + ["Romance"],
        }
    )
    rows = []
    for user in range(1, N_USERS + 1):
        home, away = (ACTION, ROMANCE) if user % 2 else (ROMANCE, ACTION)
        picks = list(rng.choice(home, size=12, replace=False)) + list(
            rng.choice(away, size=1, replace=False)
        )
        for t, movie in enumerate(picks):
            rating = 4.5 if movie in home else 2.0
            rows.append((user, int(movie), rating, 1_000_000 + user * 1_000 + t))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    ratings = ratings.astype({"rating": "float32"})
    tags = pd.DataFrame(
        {
            "userId": [1, 2, 3],
            "movieId": [1, 21, UNRATED],
            "tag": ["explosions", "tearjerker", "tearjerker"],
            "timestamp": [1, 1, 1],
        }
    )
    movies["display_title"] = movies["title"].map(display_title)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)")[0].astype("Int64")
    movies["imdbId"] = pd.array(range(100, 100 + len(movies)), dtype="Int64")
    return MovieLens(ratings=ratings, movies=movies, tags=tags)


@pytest.fixture(scope="session")
def ml() -> MovieLens:
    return make_movielens()
