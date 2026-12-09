# 🎬 CineMatch: Hybrid Movie Recommender

[![CI](https://github.com/Sparsh-khanal75/movie-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/Sparsh-khanal75/movie-recommender/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CineMatch recommends movies from a handful of films you like and tells you **why** for each pick ("Because you liked *Inception*"). It blends four models: **EASE**, **matrix factorisation**, item-to-item collaborative filtering and content-based filtering. It is trained on 100k MovieLens ratings and served through a FastAPI service and a small web page.

The focus is on **honest evaluation**. Models are tested on each user's *future* ratings rather than a random split, the hybrid's weights are tuned on a separate validation period, and CI fails any change that makes recommendations worse.

![CineMatch web page](docs/screenshot.png)

## Results

MovieLens `ml-latest-small` (100,836 ratings · 610 users · 9,742 movies). Test set = the newest 20% of every user's ratings; a hit is a held-out film the user rated ≥ 4. Films the user has already seen are never recommended. Full report: [`reports/metrics.json`](reports/metrics.json).

| Model | Precision@10 | Recall@10 | **NDCG@10** | Hit rate@10 | Catalogue coverage | Novelty |
|---|---|---|---|---|---|---|
| Popularity (baseline) | 0.057 | 0.050 | 0.074 | 31.9% | 1.0% | 1.52 |
| Content-based (TF-IDF) | 0.008 | 0.009 | 0.010 | 7.1% | 17.6% | 6.63 |
| Item-kNN | 0.069 | 0.067 | 0.091 | 37.2% | 5.4% | 2.30 |
| PureSVD (matrix factorisation) | 0.070 | 0.071 | 0.089 | 39.7% | 5.5% | 2.27 |
| EASE | 0.082 | 0.083 | 0.102 | 45.4% | 6.2% | 2.36 |
| **Hybrid** | **0.084** | **0.087** | **0.105** | **46.0%** | 5.1% | 2.19 |

- The hybrid scores **+41% NDCG@10** over the popularity baseline, with **5× the catalogue coverage**.
- For **cold-start users** (≤ 30 ratings at the cutoff, 167 users) the hybrid's lead grows to **+66% NDCG@10** (0.091 vs 0.055), with a hit rate of 37% against 21%.
- **What didn't help:** most of the gain comes from EASE. Blending adds only +2.4% NDCG on top of it. The content model is weak at predicting what people watch next, and the tuner gave it zero weight. It is still used where it does help: similar-movie search and films that have no ratings yet.

Absolute numbers are lower than many tutorials report because predicting a user's *next* films is much harder than filling random holes in their history. A random split lets the model peek at the future.

## How it works

```
ratings ──► temporal split ──► train ──┬─► EASE        ──┐
                                       ├─► PureSVD     ──┤ per-user z-scores
tags, genres ──► TF-IDF features ──────┼─► Content     ──┼─► weighted blend ──► top-N ──► "Because you liked …"
                                       ├─► Item-kNN    ──┤  (weights tuned on
                                       └─► Popularity  ──┘   validation split)
```

| Model | Idea |
|---|---|
| **EASE** ([Steck, 2019](https://arxiv.org/abs/1905.03375)) | A linear item-to-item model with a closed-form solution. It learns which films predict which others, including negative weights. |
| **PureSVD** | Truncated SVD of the user × movie matrix. A user's history is projected into a 20-factor taste space and back. |
| **Item-kNN** | Cosine similarity between films based on who watched them, top-100 neighbours, with shrinkage for small overlaps. |
| **Content-based** | TF-IDF over genres, release decade and user tags. The user profile is the mean of the films they watched. |
| **Popularity** | The baseline every model has to beat. |

**Explanations come from the model itself.** The reason shown is the watched film with the largest EASE weight towards the recommended one. It is the model's actual reasoning, not a similarity search run afterwards.

**New users need no retraining.** Every model scores from a vector of watched films. A visitor who picks five movies is "folded in" at request time, in about 1 ms.

**Leakage checks:**
- Splits are per-user and by time.
- User tags written during the test period are removed from the content features, because a tag reveals that the user watched the film.
- Hybrid weights are searched on a validation period cut from the training data only, so the test period is never used for tuning.

## Quick start

```bash
pip install -e ".[dev]"
python scripts/download_data.py                # MovieLens ml-latest-small, ~1 MB
uvicorn cinematch.api:app --port 8000          # open http://localhost:8000
```

Or with Docker:

```bash
docker build -t cinematch .
docker run -p 8000:8000 cinematch
```

Reproduce the results table (about 2 minutes on a laptop):

```bash
python -m cinematch.evaluate --data data/ml-latest-small --out reports/metrics.json --gate
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/recommendations` | `{"liked_movie_ids": [79132, 58559], "k": 10}` → recommendations for a new user |
| `GET` | `/users/{id}/recommendations?k=10` | Recommendations for an existing MovieLens user |
| `GET` | `/movies/{id}/similar?k=10` | Movies like this one (co-viewing + metadata) |
| `GET` | `/movies/search?q=matrix` | Title search |
| `GET` | `/health` | Status and the hybrid weights in use |

Interactive docs at `/docs`. One item from the response to the `POST` example above:

```json
{
  "movie_id": 91529,
  "title": "The Dark Knight Rises (2012)",
  "genres": ["Action", "Adventure", "Crime", "IMAX"],
  "year": 2012,
  "imdb_url": "https://www.imdb.com/title/tt1345836/",
  "score": 14.6377,
  "because": "The Dark Knight (2008)"
}
```

## Engineering

- **Tests:** 36 pytest tests at 94% coverage. They cover metrics checked against hand calculations, the time-split leakage rules, each model's behaviour on synthetic data with known taste groups, and the API including bad input.
- **CI (GitHub Actions):**
  - Ruff lint and format checks, and tests on Python 3.11 and 3.12.
  - Full MovieLens evaluation with a **quality gate**: the build fails unless the hybrid beats popularity by at least 25% NDCG@10 overall and also beats it for cold-start users.
  - A Docker build plus a smoke test against the running container.
- **Security:**
  - Input limits on every endpoint.
  - A strict Content-Security-Policy and the other standard security headers.
  - The page inserts text only with `textContent`, never `innerHTML`.
  - The container runs as a non-root user.
  - The dataset is extracted only by explicit file name, so a crafted archive cannot write elsewhere.

## Project layout

```
cinematch/
  data.py         download + load MovieLens
  split.py        per-user temporal split, tag leakage filter
  features.py     interaction matrices, TF-IDF content features
  models.py       Popularity, ContentBased, ItemKNN, PureSVD, EASE, Hybrid
  metrics.py      precision / recall / NDCG / hit rate / coverage / novelty
  evaluate.py     tuning, test report, quality gate (CLI)
  service.py      trained recommender, explanations, search
  api.py          FastAPI app + web page
tests/            pytest suite on synthetic data
reports/          committed evaluation report
```

## Limitations and next steps

- `ml-latest-small` is small and old (ratings 1996–2018). Results on a larger, newer log could rank the models differently.
- The per-user split still lets one user's training data include other users' later ratings. A single global time cutoff would be stricter, but it leaves too few test users at this dataset's size.
- Next: re-ranking for diversity (MMR), implicit-feedback ALS, and a bootstrap confidence interval for each metric.

## Data

[MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens Research, University of Minnesota. The data is downloaded at setup time and is not stored in this repository. See the [GroupLens terms of use](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).

*F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.*
