"""Shared setup for offline experiments: split, matrices, features, ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import MovieLens
from .features import Catalog, content_features, interaction_matrix
from .metrics import ranking_metrics, top_k
from .models import Recommender
from .split import tags_known_before, temporal_user_split

RELEVANT_RATING = 4.0  # a held-out film counts as a hit only if the user liked it


@dataclass
class Experiment:
    catalog: Catalog
    user_index: dict[int, int]
    X_train: sp.csr_matrix
    item_features: sp.csr_matrix
    eval_rows: np.ndarray  # matrix rows of users with at least one relevant test item
    relevant: list[set[int]]
    train_ratings: pd.DataFrame
    test_ratings: pd.DataFrame

    def evaluate(self, model_or_scores, k: int = 10) -> dict[str, float]:
        X_eval = self.X_train[self.eval_rows]
        scores = (
            model_or_scores
            if isinstance(model_or_scores, np.ndarray)
            else model_or_scores.score(X_eval)
        )
        recs = top_k(scores, k, exclude=X_eval)
        popularity = np.asarray(self.X_train.sum(axis=0)).ravel()
        return ranking_metrics(recs, self.relevant, k, popularity, self.X_train.shape[0])

    def score(self, model: Recommender) -> np.ndarray:
        return model.score(self.X_train[self.eval_rows])


def build_experiment(
    ratings: pd.DataFrame,
    tags: pd.DataFrame,
    catalog: Catalog,
    test_frac: float = 0.2,
    min_ratings: int = 10,
) -> Experiment:
    """Split ``ratings`` by time and prepare everything a model needs."""
    split = temporal_user_split(ratings, test_frac=test_frac, min_ratings=min_ratings)
    users = np.sort(ratings["userId"].unique())
    user_index = {int(u): i for i, u in enumerate(users)}
    X_train = interaction_matrix(split.train, user_index, catalog)
    item_features = content_features(catalog, tags_known_before(tags, split.cutoffs))

    liked = split.test[split.test["rating"] >= RELEVANT_RATING]
    liked = liked[liked["movieId"].isin(catalog.item_index)]
    by_user = liked.groupby("userId")["movieId"].apply(
        lambda s: {catalog.item_index[int(m)] for m in s}
    )
    eval_users = [u for u in users if u in by_user.index]
    return Experiment(
        catalog=catalog,
        user_index=user_index,
        X_train=X_train,
        item_features=item_features,
        eval_rows=np.array([user_index[int(u)] for u in eval_users], dtype=int),
        relevant=[by_user[u] for u in eval_users],
        train_ratings=split.train,
        test_ratings=split.test,
    )


def validation_and_test(ml: MovieLens, test_frac: float = 0.2) -> tuple[Experiment, Experiment]:
    """Two nested experiments.

    * ``validation``: trains on the oldest 64% of each user's history and is
      scored on the next 16%. Used only for choosing hyperparameters and
      hybrid weights.
    * ``test``: trains on the oldest 80% and is scored on the newest 20%,
      which no tuning step ever looked at.
    """
    catalog = Catalog(ml.movies)
    test = build_experiment(ml.ratings, ml.tags, catalog, test_frac=test_frac)
    # The validation split is cut from the test experiment's training data only.
    validation = build_experiment(
        test.train_ratings, _tags_in(ml.tags, test.train_ratings), catalog, test_frac=test_frac
    )
    return validation, test


def _tags_in(tags: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Tags applied before each user's first held-out (test) rating."""
    last_train = train.groupby("userId")["timestamp"].max()
    limit = tags["userId"].map(last_train)
    keep = limit.isna() | (tags["timestamp"] <= limit)
    return tags[keep.to_numpy()].reset_index(drop=True)
