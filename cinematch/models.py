"""Recommendation models.

Every model shares one interface:

* ``fit(X)`` learns from a users x items interaction matrix.
* ``score(X_users)`` returns a dense ``(n_users, n_items)`` score array for
  any interaction rows, including users the model never saw in training.
  That makes cold-start ("I liked these five films") a normal call.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize


class Recommender:
    name = "base"

    def fit(self, X: sp.csr_matrix) -> Recommender:  # pragma: no cover - interface
        raise NotImplementedError

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class Popularity(Recommender):
    """Recommends what most people watched. The baseline everything must beat."""

    name = "popularity"

    def fit(self, X: sp.csr_matrix) -> Popularity:
        counts = np.asarray(X.sum(axis=0)).ravel()
        self.scores_ = (counts / max(counts.max(), 1.0)).astype(np.float32)
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.scores_, (X_users.shape[0], 1))


class ContentBased(Recommender):
    """Matches a user's taste profile to movie metadata (genres, decade, tags).

    The profile is the mean of the feature vectors of the movies the user
    watched. Works for movies with no ratings at all.
    """

    name = "content"

    def __init__(self, item_features: sp.csr_matrix):
        self.item_features = item_features

    def fit(self, X: sp.csr_matrix) -> ContentBased:
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        profiles = normalize(X_users @ self.item_features, norm="l2")
        return np.asarray((profiles @ self.item_features.T).todense(), dtype=np.float32)


class ItemKNN(Recommender):
    """Item-to-item collaborative filtering with cosine similarity.

    Keeps the ``k`` nearest neighbours per item. ``shrink`` damps
    similarities that rest on only a few co-viewers.
    """

    name = "itemknn"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, X: sp.csr_matrix) -> ItemKNN:
        X = sp.csr_matrix(X, dtype=np.float32)
        co = (X.T @ X).toarray()
        norms = np.sqrt(np.diag(co))
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)
        if self.k < sim.shape[0]:
            drop = np.argpartition(-sim, self.k, axis=0)[self.k :, :]
            np.put_along_axis(sim, drop, 0.0, axis=0)
        self.similarity_ = sp.csr_matrix(sim.astype(np.float32))
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return np.asarray((X_users @ self.similarity_).todense(), dtype=np.float32)


class PureSVD(Recommender):
    """Matrix factorisation by truncated SVD of the interaction matrix.

    Scores are ``x V V^T``: the user's history projected onto the latent
    taste space and back, so new users fold in without retraining.
    """

    name = "svd"

    def __init__(self, factors: int = 50, seed: int = 42):
        self.factors = factors
        self.seed = seed

    def fit(self, X: sp.csr_matrix) -> PureSVD:
        X = sp.csr_matrix(X, dtype=np.float64)
        k = min(self.factors, min(X.shape) - 1)
        v0 = np.random.default_rng(self.seed).standard_normal(min(X.shape))
        _, _, vt = svds(X, k=k, v0=v0)
        self.item_factors_ = vt.T.astype(np.float32)
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        latent = X_users @ self.item_factors_
        return np.asarray(latent @ self.item_factors_.T, dtype=np.float32)


class EASE(Recommender):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

    A linear item-item model with a closed-form solution. It learns which
    films predict which others, including negative weights, and is one of
    the strongest known baselines for top-N recommendation. Items with
    fewer than ``min_count`` interactions are left out of the solve to keep
    the matrix inversion small; the hybrid's content model covers them.
    """

    name = "ease"

    def __init__(self, l2: float = 500.0, min_count: int = 2):
        self.l2 = l2
        self.min_count = min_count

    def fit(self, X: sp.csr_matrix) -> EASE:
        X = sp.csr_matrix(X, dtype=np.float64)
        counts = np.asarray(X.sum(axis=0)).ravel()
        self.active_ = np.flatnonzero(counts >= self.min_count)
        Xa = X[:, self.active_]
        gram = (Xa.T @ Xa).toarray()
        gram[np.diag_indices_from(gram)] += self.l2
        precision = np.linalg.inv(gram)
        weights = precision / (-np.diag(precision))
        np.fill_diagonal(weights, 0.0)
        self.weights_ = weights.astype(np.float32)
        self.n_items_ = X.shape[1]
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        out = np.zeros((X_users.shape[0], self.n_items_), dtype=np.float32)
        out[:, self.active_] = np.asarray(X_users[:, self.active_] @ self.weights_)
        return out


def standardise(scores: np.ndarray) -> np.ndarray:
    """Per-user z-scores so models on different scales can be blended."""
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return (scores - mean) / np.where(std > 0, std, 1.0)


class Hybrid(Recommender):
    """Weighted blend of standardised scores from several models."""

    name = "hybrid"

    def __init__(self, models: dict[str, Recommender], weights: dict[str, float]):
        unknown = set(weights) - set(models)
        if unknown:
            raise ValueError(f"weights for unknown models: {sorted(unknown)}")
        self.models = models
        self.weights = weights

    def fit(self, X: sp.csr_matrix) -> Hybrid:
        for name, model in self.models.items():
            if self.weights.get(name, 0.0) > 0:
                model.fit(X)
        return self

    def score(self, X_users: sp.csr_matrix) -> np.ndarray:
        return blend(
            {n: m.score(X_users) for n, m in self.models.items() if self.weights.get(n, 0) > 0},
            self.weights,
        )


def blend(component_scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = None
    for name, scores in component_scores.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        part = w * standardise(scores)
        total = part if total is None else total + part
    if total is None:
        raise ValueError("at least one model needs a positive weight")
    return total.astype(np.float32)
