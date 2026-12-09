"""Top-N ranking metrics."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def top_k(scores: np.ndarray, k: int, exclude: sp.csr_matrix | None = None) -> np.ndarray:
    """Indices of the ``k`` best items per row, best first, skipping ``exclude``."""
    scores = np.array(scores, dtype=np.float32, copy=True)
    if exclude is not None:
        rows, cols = exclude.nonzero()
        scores[rows, cols] = -np.inf
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def ranking_metrics(
    recommended: np.ndarray,
    relevant: list[set[int]],
    k: int,
    item_popularity: np.ndarray,
    n_users_train: int,
) -> dict[str, float]:
    """Precision, recall, NDCG and hit rate at ``k``, plus coverage and novelty.

    * recall@k is hits / number of relevant items.
    * NDCG uses binary relevance.
    * coverage is the share of the catalogue recommended to at least one user.
    * novelty is the mean self-information, -log2(share of users who watched
      the item); higher means less obvious recommendations.
    """
    recommended = recommended[:, :k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    precision, recall, ndcg, hits = [], [], [], []
    for recs, rel in zip(recommended, relevant, strict=True):
        if not rel:
            continue
        gains = np.fromiter((item in rel for item in recs), dtype=float, count=len(recs))
        n_hit = gains.sum()
        ideal = discounts[: min(len(rel), k)].sum()
        precision.append(n_hit / k)
        recall.append(n_hit / len(rel))
        ndcg.append(float(gains @ discounts[: len(recs)]) / ideal)
        hits.append(float(n_hit > 0))

    share = (item_popularity + 1.0) / (n_users_train + 1.0)
    novelty = float(np.mean(-np.log2(share[recommended])))
    n_items = len(item_popularity)
    return {
        f"precision@{k}": float(np.mean(precision)),
        f"recall@{k}": float(np.mean(recall)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        f"hit_rate@{k}": float(np.mean(hits)),
        "coverage": len(np.unique(recommended)) / n_items,
        "novelty": novelty,
        "users_evaluated": len(ndcg),
    }
