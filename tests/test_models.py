import numpy as np
import pytest

from cinematch.evaluate import check_gate, tune_weights
from cinematch.experiment import build_experiment
from cinematch.features import Catalog, content_features, fold_in, interaction_matrix
from cinematch.metrics import top_k
from cinematch.models import EASE, ContentBased, Hybrid, ItemKNN, Popularity, PureSVD

from .conftest import ACTION, ROMANCE, UNRATED


@pytest.fixture(scope="module")
def setup(ml):
    catalog = Catalog(ml.movies)
    users = sorted(ml.ratings["userId"].unique())
    X = interaction_matrix(ml.ratings, {u: i for i, u in enumerate(users)}, catalog)
    return catalog, X, content_features(catalog, ml.tags)


def all_models(features):
    return [
        Popularity(),
        ContentBased(features),
        ItemKNN(k=10, shrink=1),
        PureSVD(factors=4),
        EASE(l2=5.0, min_count=1),
    ]


def test_every_model_scores_every_item(setup):
    catalog, X, features = setup
    for model in all_models(features):
        scores = model.fit(X).score(X[:3])
        assert scores.shape == (3, catalog.n_items), model.name
        assert np.isfinite(scores).all(), model.name


@pytest.mark.parametrize("name", ["content", "itemknn", "svd", "ease"])
def test_personalised_models_stay_in_the_users_taste_group(setup, name):
    catalog, X, features = setup
    model = {m.name: m for m in all_models(features)}[name].fit(X)
    user = fold_in(ACTION[:5], catalog)  # a new user who likes action
    recs = top_k(model.score(user), 5, exclude=user)[0]
    action = {catalog.item_index[m] for m in ACTION}
    assert sum(r in action for r in recs) >= 4, name


def test_content_model_can_recommend_unrated_movies(setup):
    catalog, X, features = setup
    model = ContentBased(features).fit(X)
    scores = model.score(fold_in(ROMANCE[:3], catalog))[0]
    unrated = catalog.item_index[UNRATED]
    assert scores[unrated] > scores[catalog.item_index[ACTION[0]]]


def test_hybrid_rejects_unknown_weights(setup):
    _, _, features = setup
    with pytest.raises(ValueError):
        Hybrid({"popularity": Popularity()}, {"nope": 1.0})


def test_tuning_and_quality_gate_on_synthetic_data(ml):
    exp = build_experiment(ml.ratings, ml.tags, Catalog(ml.movies))
    models = {m.name: m.fit(exp.X_train) for m in all_models(exp.item_features)}
    weights, ndcg = tune_weights(exp, models, step=0.5)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert ndcg >= exp.evaluate(models["popularity"])["ndcg@10"]

    report = {
        "protocol": {"k": 10},
        "test": {"hybrid": {"ndcg@10": 0.12}, "popularity": {"ndcg@10": 0.08}},
        "cold_start": {"results": {"hybrid": {"ndcg@10": 0.09}, "popularity": {"ndcg@10": 0.05}}},
    }
    assert check_gate(report, min_lift=0.25) == []
    report["test"]["hybrid"]["ndcg@10"] = 0.09
    assert len(check_gate(report, min_lift=0.25)) == 1


def test_evaluate_cli_writes_a_report(tmp_path, ml):
    import json

    from cinematch.evaluate import main

    ml.ratings.to_csv(tmp_path / "ratings.csv", index=False)
    ml.movies[["movieId", "title", "genres"]].to_csv(tmp_path / "movies.csv", index=False)
    ml.tags.to_csv(tmp_path / "tags.csv", index=False)
    out = tmp_path / "metrics.json"
    assert main(["--data", str(tmp_path), "--out", str(out), "--step", "0.5"]) == 0
    report = json.loads(out.read_text())
    assert set(report["test"]) == {"popularity", "content", "itemknn", "svd", "ease", "hybrid"}
    assert report["test"]["hybrid"]["users_evaluated"] > 0
