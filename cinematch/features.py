"""Index mappings, interaction matrices and content features."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass
class Catalog:
    """Maps MovieLens ids to contiguous matrix indices.

    Every movie in ``movies.csv`` gets an index, including ones nobody has
    rated yet, so the content model can still recommend them.
    """

    movies: pd.DataFrame
    item_ids: np.ndarray = field(init=False)
    item_index: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self.movies = self.movies.reset_index(drop=True)
        self.item_ids = self.movies["movieId"].to_numpy()
        self.item_index = {int(m): i for i, m in enumerate(self.item_ids)}

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def items_to_indices(self, movie_ids) -> np.ndarray:
        return np.array([self.item_index[int(m)] for m in movie_ids if int(m) in self.item_index])


def interaction_matrix(
    ratings: pd.DataFrame, user_index: dict[int, int], catalog: Catalog
) -> sp.csr_matrix:
    """Binary users x items matrix: 1 where the user rated the movie.

    Treating any rating as a signal of interest works better for top-N
    ranking than using the star value: choosing to watch a film says more
    than the score given afterwards.
    """
    known = ratings["movieId"].isin(catalog.item_index) & ratings["userId"].isin(user_index)
    ratings = ratings[known]
    rows = ratings["userId"].map(user_index).to_numpy()
    cols = ratings["movieId"].map(catalog.item_index).to_numpy()
    data = np.ones(len(ratings), dtype=np.float32)
    shape = (len(user_index), catalog.n_items)
    matrix = sp.csr_matrix((data, (rows, cols)), shape=shape)
    matrix.data[:] = 1.0  # collapse any duplicate (user, movie) pairs
    return matrix


def fold_in(movie_ids, catalog: Catalog) -> sp.csr_matrix:
    """A one-row interaction matrix for a user who is not in the training data."""
    cols = np.unique(catalog.items_to_indices(movie_ids))
    data = np.ones(len(cols), dtype=np.float32)
    return sp.csr_matrix((data, (np.zeros(len(cols), dtype=int), cols)), shape=(1, catalog.n_items))


def _tokens(text: str) -> str:
    return "_".join(text.lower().replace("-", " ").split())


def _identity(doc):
    return doc


def content_features(catalog: Catalog, tags: pd.DataFrame) -> sp.csr_matrix:
    """TF-IDF item features from genres, release decade and user tags (L2-normalised rows)."""
    tag_tokens: dict[int, list[str]] = defaultdict(list)
    for movie_id, tag in zip(tags["movieId"].to_numpy(), tags["tag"].to_numpy(), strict=True):
        if tag:
            tag_tokens[int(movie_id)].append(f"tag:{_tokens(tag)}")

    docs = []
    for movie_id, genres, year in catalog.movies[["movieId", "genres", "year"]].itertuples(
        index=False
    ):
        doc = [f"genre:{_tokens(g)}" for g in genres.split("|") if g != "(no genres listed)"]
        if pd.notna(year):
            doc.append(f"decade:{int(year) // 10 * 10}s")
        doc.extend(tag_tokens.get(int(movie_id), []))
        docs.append(doc)

    vectorizer = TfidfVectorizer(analyzer=_identity, sublinear_tf=True, min_df=1)
    features = vectorizer.fit_transform(docs).astype(np.float32)
    return normalize(features, norm="l2", copy=False).tocsr()
