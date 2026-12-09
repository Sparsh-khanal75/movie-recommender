"""Offline evaluation: tune on validation, report on an untouched test split.

    python -m cinematch.evaluate --data data/ml-latest-small --out reports/metrics.json --gate

With ``--gate`` the command exits non-zero if the hybrid fails to beat the
popularity baseline by the required margin, which is how CI blocks a change
that makes recommendations worse.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import MODEL_PARAMS
from .data import DEFAULT_DATA_DIR, load
from .experiment import Experiment, validation_and_test
from .models import EASE, ContentBased, ItemKNN, Popularity, PureSVD, Recommender, standardise

COLD_START_MAX_RATINGS = 30


def make_models(item_features) -> dict[str, Recommender]:
    return {
        "popularity": Popularity(),
        "content": ContentBased(item_features),
        "itemknn": ItemKNN(**MODEL_PARAMS["itemknn"]),
        "svd": PureSVD(**MODEL_PARAMS["svd"]),
        "ease": EASE(**MODEL_PARAMS["ease"]),
    }


def _weight_grid(names: list[str], step: float):
    """All weight vectors on the simplex with the given step."""
    units = round(1 / step)
    for combo in itertools.product(range(units + 1), repeat=len(names)):
        if sum(combo) == units:
            yield dict(zip(names, (c / units for c in combo), strict=True))


def tune_weights(
    exp: Experiment, models: dict[str, Recommender], k: int = 10, step: float = 0.1
) -> tuple[dict[str, float], float]:
    """Grid-search hybrid weights that maximise NDCG@k on ``exp``."""
    X_eval = exp.X_train[exp.eval_rows]
    rows, cols = X_eval.nonzero()
    z = {name: standardise(model.score(X_eval)) for name, model in models.items()}
    names = list(z)
    best_weights, best_ndcg = {}, -1.0
    for weights in _weight_grid(names, step):
        scores = sum(w * z[n] for n, w in weights.items() if w > 0)
        scores[rows, cols] = -np.inf
        ndcg = exp.evaluate(scores, k=k)[f"ndcg@{k}"]
        if ndcg > best_ndcg + 1e-12:
            best_weights, best_ndcg = weights, ndcg
    return {n: w for n, w in best_weights.items() if w > 0}, best_ndcg


def _hybrid_scores(models, weights, X_users) -> np.ndarray:
    return sum(w * standardise(models[n].score(X_users)) for n, w in weights.items())


def run(data_dir: Path, k: int = 10, step: float = 0.1) -> dict:
    started = time.perf_counter()
    ml = load(data_dir)
    validation, test = validation_and_test(ml)

    # 1. Tune hybrid weights on validation only.
    val_models = make_models(validation.item_features)
    for model in val_models.values():
        model.fit(validation.X_train)
    weights, val_ndcg = tune_weights(validation, val_models, k=k, step=step)

    # 2. Refit on the full training period and score the untouched test split.
    models = make_models(test.item_features)
    for model in models.values():
        model.fit(test.X_train)

    X_eval = test.X_train[test.eval_rows]
    results = {name: test.evaluate(model, k=k) for name, model in models.items()}
    hybrid = _hybrid_scores(models, weights, X_eval)
    results["hybrid"] = test.evaluate(hybrid, k=k)

    # 3. Cold-start slice: users with little history at the cutoff.
    history = np.asarray(X_eval.sum(axis=1)).ravel()
    cold = history <= COLD_START_MAX_RATINGS
    cold_exp = _subset(test, cold)
    cold_results = {
        "popularity": cold_exp.evaluate(models["popularity"], k=k),
        "hybrid": cold_exp.evaluate(hybrid[cold], k=k),
    }

    return {
        "dataset": {
            "name": "MovieLens ml-latest-small",
            "ratings": int(len(ml.ratings)),
            "users": int(ml.ratings["userId"].nunique()),
            "movies": int(len(ml.movies)),
        },
        "protocol": {
            "split": "per-user temporal: newest 20% of each user's ratings held out",
            "relevant": "held-out movies rated >= 4.0",
            "seen_items_excluded": True,
            "k": k,
            "tuning": "hybrid weights grid-searched on a validation split cut from training data",
        },
        "hybrid_weights": weights,
        "validation_ndcg": round(val_ndcg, 4),
        "test": {name: _round(m) for name, m in results.items()},
        "cold_start": {
            "max_train_ratings": COLD_START_MAX_RATINGS,
            "users": int(cold.sum()),
            "results": {name: _round(m) for name, m in cold_results.items()},
        },
        "model_params": MODEL_PARAMS,
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }


def _subset(exp: Experiment, mask: np.ndarray) -> Experiment:
    return Experiment(
        catalog=exp.catalog,
        user_index=exp.user_index,
        X_train=exp.X_train,
        item_features=exp.item_features,
        eval_rows=exp.eval_rows[mask],
        relevant=[r for r, keep in zip(exp.relevant, mask, strict=True) if keep],
        train_ratings=exp.train_ratings,
        test_ratings=exp.test_ratings,
    )


def _round(metrics: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}


def check_gate(report: dict, min_lift: float) -> list[str]:
    """Return a list of failures; empty means the gate passed."""
    k = report["protocol"]["k"]
    key = f"ndcg@{k}"
    test = report["test"]
    failures = []
    hybrid, baseline = test["hybrid"][key], test["popularity"][key]
    if hybrid < baseline * (1 + min_lift):
        failures.append(
            f"hybrid {key}={hybrid:.4f} is not {min_lift:.0%} above popularity ({baseline:.4f})"
        )
    cold = report["cold_start"]["results"]
    if cold["hybrid"][key] <= cold["popularity"][key]:
        failures.append("hybrid does not beat popularity for cold-start users")
    return failures


def format_table(report: dict) -> str:
    k = report["protocol"]["k"]
    cols = [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hit_rate@{k}", "coverage", "novelty"]
    lines = ["| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, metrics in report["test"].items():
        cells = " | ".join(f"{metrics[c]:.4f}" for c in cols)
        lines.append(f"| {name} | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--step", type=float, default=0.1, help="hybrid weight grid step")
    parser.add_argument("--gate", action="store_true", help="fail if quality targets are missed")
    parser.add_argument("--min-lift", type=float, default=0.25)
    args = parser.parse_args(argv)

    report = run(args.data, k=args.k, step=args.step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))
    print(f"\nhybrid weights: {report['hybrid_weights']}")
    print(f"cold-start ({report['cold_start']['users']} users): {report['cold_start']['results']}")

    if args.gate:
        failures = check_gate(report, args.min_lift)
        for failure in failures:
            print(f"QUALITY GATE FAILED: {failure}", file=sys.stderr)
        if failures:
            return 1
        print("quality gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
