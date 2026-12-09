import numpy as np
import pytest
import scipy.sparse as sp

from cinematch.metrics import ranking_metrics, top_k


def test_top_k_orders_and_excludes_seen():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]], dtype=np.float32)
    seen = sp.csr_matrix(np.array([[0, 1, 0, 0]]))
    assert top_k(scores, 2).tolist() == [[1, 3]]
    assert top_k(scores, 2, exclude=seen).tolist() == [[3, 2]]


def test_ranking_metrics_match_hand_calculation():
    recommended = np.array([[3, 0, 1], [2, 1, 0]])
    relevant = [{0, 4}, {9}]  # user 1 hits nothing
    popularity = np.array([4.0, 2.0, 1.0, 0.0, 0.0])
    m = ranking_metrics(recommended, relevant, k=3, item_popularity=popularity, n_users_train=4)

    # User 0: one hit at rank 2. DCG = 1/log2(3); ideal = 1 + 1/log2(3).
    ndcg0 = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert m["precision@3"] == pytest.approx((1 / 3 + 0) / 2)
    assert m["recall@3"] == pytest.approx((1 / 2 + 0) / 2)
    assert m["ndcg@3"] == pytest.approx(ndcg0 / 2)
    assert m["hit_rate@3"] == pytest.approx(0.5)
    assert m["coverage"] == pytest.approx(4 / 5)
    assert m["users_evaluated"] == 2


def test_users_without_relevant_items_are_skipped():
    m = ranking_metrics(
        np.array([[0], [1]]), [set(), {1}], k=1, item_popularity=np.ones(2), n_users_train=2
    )
    assert m["users_evaluated"] == 1
    assert m["precision@1"] == 1.0
