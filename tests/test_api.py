import pytest
from fastapi.testclient import TestClient

from cinematch.api import create_app
from cinematch.service import RecommenderService

from .conftest import ACTION, ROMANCE, UNRATED

WEIGHTS = {"popularity": 0.1, "svd": 0.1, "ease": 0.8}


@pytest.fixture(scope="module")
def service(ml):
    return RecommenderService(ml, weights=WEIGHTS)


@pytest.fixture(scope="module")
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["movies"] == 41 and body["users"] == 60


def test_search_puts_prefix_matches_first(client):
    res = client.get("/movies/search", params={"q": "the love story 2"})
    assert res.status_code == 200
    titles = [m["title"] for m in res.json()]
    assert titles and all(t.startswith("The Love Story 2") for t in titles)


def test_new_user_gets_explained_recommendations_in_their_taste(client):
    res = client.post("/recommendations", json={"liked_movie_ids": ROMANCE[:4], "k": 5})
    assert res.status_code == 200
    recs = res.json()
    assert len(recs) == 5
    assert not {r["movie_id"] for r in recs} & set(ROMANCE[:4])  # nothing already liked
    assert sum(r["movie_id"] in ROMANCE for r in recs) >= 4
    assert all(r["because"] for r in recs)
    assert recs[0]["imdb_url"].startswith("https://www.imdb.com/title/tt")


def test_existing_user(client):
    recs = client.get("/users/1/recommendations", params={"k": 3}).json()
    assert len(recs) == 3


def test_similar_movies(client):
    recs = client.get(f"/movies/{ACTION[0]}/similar", params={"k": 5}).json()
    assert ACTION[0] not in {r["movie_id"] for r in recs}
    assert sum(r["movie_id"] in ACTION for r in recs) >= 4


def test_similar_for_an_unrated_movie_uses_metadata(client):
    recs = client.get(f"/movies/{UNRATED}/similar", params={"k": 5}).json()
    assert all("Romance" in r["genres"] for r in recs)


@pytest.mark.parametrize(
    ("method", "url", "kwargs", "status"),
    [
        ("get", "/users/9999/recommendations", {}, 404),
        ("get", "/movies/9999/similar", {}, 404),
        ("post", "/recommendations", {"json": {"liked_movie_ids": [9999]}}, 404),
        ("post", "/recommendations", {"json": {"liked_movie_ids": []}}, 422),
        ("get", "/users/1/recommendations?k=500", {}, 422),
        ("get", "/movies/search?q=" + "x" * 101, {}, 422),
    ],
)
def test_bad_input_is_rejected(client, method, url, kwargs, status):
    assert getattr(client, method)(url, **kwargs).status_code == status


def test_web_page_and_security_headers(client):
    res = client.get("/")
    assert res.status_code == 200 and "CineMatch" in res.text
    assert "default-src 'self'" in res.headers["content-security-policy"]
    assert res.headers["x-content-type-options"] == "nosniff"
    assert client.get("/static/app.js").status_code == 200
