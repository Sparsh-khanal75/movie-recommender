"""Download and load the MovieLens ``ml-latest-small`` dataset."""

from __future__ import annotations

import io
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ML_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED_FILES = ("ratings.csv", "movies.csv", "tags.csv", "links.csv")
DEFAULT_DATA_DIR = Path(os.environ.get("CINEMATCH_DATA_DIR", "data/ml-latest-small"))

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
_ARTICLE_RE = re.compile(r"^(?P<name>.*?), (?P<article>The|A|An) \((?P<year>\d{4})\)\s*$")


@dataclass(frozen=True)
class MovieLens:
    """The three tables the recommender uses."""

    ratings: pd.DataFrame  # userId, movieId, rating, timestamp
    movies: pd.DataFrame  # movieId, title, display_title, genres, year
    tags: pd.DataFrame  # userId, movieId, tag, timestamp


def download(dest_root: Path = Path("data"), url: str = ML_SMALL_URL) -> Path:
    """Download and extract the dataset unless it is already present.

    Only the four expected CSV files are extracted, by explicit member name,
    so a crafted archive cannot write anywhere else.
    """
    target = dest_root / "ml-latest-small"
    if all((target / name).exists() for name in REQUIRED_FILES):
        return target
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in REQUIRED_FILES:
            (target / name).write_bytes(archive.read(f"ml-latest-small/{name}"))
    return target


def display_title(title: str) -> str:
    """Turn ``"Matrix, The (1999)"`` into ``"The Matrix (1999)"``."""
    match = _ARTICLE_RE.match(title)
    if not match:
        return title.strip()
    return f"{match['article']} {match['name']} ({match['year']})"


def load(data_dir: Path | str = DEFAULT_DATA_DIR) -> MovieLens:
    """Read the CSVs into typed DataFrames."""
    data_dir = Path(data_dir)
    missing = [n for n in REQUIRED_FILES[:3] if not (data_dir / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"{data_dir} is missing {missing}. Run `python scripts/download_data.py` first."
        )

    ratings = pd.read_csv(
        data_dir / "ratings.csv",
        dtype={"userId": "int64", "movieId": "int64", "rating": "float32", "timestamp": "int64"},
    )
    movies = pd.read_csv(data_dir / "movies.csv", dtype={"movieId": "int64", "title": "string"})
    tags = pd.read_csv(
        data_dir / "tags.csv",
        dtype={"userId": "int64", "movieId": "int64", "tag": "string", "timestamp": "int64"},
    )

    movies["title"] = movies["title"].fillna("").astype(str)
    movies["genres"] = movies["genres"].fillna("(no genres listed)").astype(str)
    movies["display_title"] = movies["title"].map(display_title)
    year = movies["title"].str.extract(_YEAR_RE, expand=False)
    movies["year"] = pd.to_numeric(year, errors="coerce").astype("Int64")
    tags["tag"] = tags["tag"].fillna("").astype(str).str.strip().str.lower()

    links_path = data_dir / "links.csv"
    if links_path.exists():
        links = pd.read_csv(links_path, usecols=["movieId", "imdbId"], dtype={"imdbId": "Int64"})
        movies = movies.merge(links, on="movieId", how="left")
    else:
        movies["imdbId"] = pd.array([pd.NA] * len(movies), dtype="Int64")

    return MovieLens(ratings=ratings, movies=movies.reset_index(drop=True), tags=tags)
