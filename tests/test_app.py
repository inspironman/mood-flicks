import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from database.auth import get_or_create_oauth_user  # noqa: E402
from database.db import Base, get_db  # noqa: E402
from api.index import app  # noqa: E402


@pytest.fixture(autouse=True)
def reset_auth_rate_limit():
    from api.routes_auth import _auth_attempts
    _auth_attempts.clear()


@pytest.fixture(autouse=True)
def disable_live_mx(monkeypatch):
    monkeypatch.setenv("VERIFY_EMAIL_MX", "false")


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_moodflicks.db"
    test_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"


def test_home_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Mood Flicks" in resp.text


def test_register_login_logout_flow(client):
    # Register
    reg = client.post(
        "/auth/register",
        json={"username": "alice_99", "email": "Alice@example.com", "password": "strongpassword1"},
    )
    assert reg.status_code == 201
    assert reg.json()["user"]["username"] == "alice_99"
    assert reg.json()["user"]["email"] == "alice@example.com"

    # Session is active
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["authenticated"] is True
    assert me.json()["user"]["username"] == "alice_99"

    # Logout
    logout = client.post("/auth/logout", headers={"Accept": "application/json"})
    assert logout.status_code == 200

    me_after = client.get("/auth/me")
    assert me_after.json()["authenticated"] is False

    # Login with email
    login = client.post(
        "/auth/login",
        json={"username": "alice@example.com", "password": "strongpassword1"},
    )
    assert login.status_code == 200
    assert login.json()["user"]["username"] == "alice_99"


def test_duplicate_and_validation_errors(client):
    client.post(
        "/auth/register",
        json={"username": "bob_user", "email": "bob@example.com", "password": "password123"},
    )
    dup = client.post(
        "/auth/register",
        json={"username": "bob_user", "email": "bob2@example.com", "password": "password123"},
    )
    assert dup.status_code == 400
    assert "already taken" in dup.json()["detail"].lower()

    short_pw = client.post(
        "/auth/register",
        json={"username": "charlie", "email": "charlie@example.com", "password": "123"},
    )
    assert short_pw.status_code == 422


def test_watchlist_requires_auth_and_persists(client):
    unauth = client.post("/api/watchlist", json={"movie_id": 27205, "title": "Inception"})
    assert unauth.status_code == 401

    client.post(
        "/auth/register",
        json={"username": "watcher", "email": "watcher@example.com", "password": "password123"},
    )
    add = client.post(
        "/api/watchlist",
        json={
            "movie_id": 27205,
            "title": "Inception",
            "vote_average": 8.4,
            "release_date": "2010-07-15",
        },
    )
    assert add.status_code == 201
    assert add.json()["saved"] is True

    page = client.get("/watchlist")
    assert page.status_code == 200
    assert "Inception" in page.text

    delete = client.delete("/api/watchlist/27205")
    assert delete.status_code == 200
    assert delete.json()["saved"] is False


def test_blocks_disposable_emails(client):
    for bad_email in ["temp@mailinator.com", "foo@10minutemail.com", "x@sub.yopmail.com"]:
        resp = client.post(
            "/auth/register",
            json={"username": "validuser1", "email": bad_email, "password": "strongpassword1"},
        )
        assert resp.status_code == 422
        assert "temporary" in str(resp.json()).lower()


def test_oauth_unconfigured_redirects_cleanly(client):
    for provider in ["google", "yahoo", "apple"]:
        resp = client.get(f"/auth/oauth/{provider}", follow_redirects=False)
        assert resp.status_code == 303
        assert "auth_error=" in resp.headers["location"]


def test_oauth_user_creation_and_linking(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    db_file = tmp_path / "oauth_test.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, future=True)

    with Session() as db:
        u1 = get_or_create_oauth_user(db, "google", "g-123", "Jane.Doe@gmail.com", "Jane Doe")
        assert u1.auth_provider == "google"
        assert u1.email == "jane.doe@gmail.com"

        # Same provider+id returns the same user
        u2 = get_or_create_oauth_user(db, "google", "g-123", "Jane.Doe@gmail.com", "Jane Doe")
        assert u1.id == u2.id


def test_movie_interactions_library_and_exclusions(client):
    # Requires auth
    unauth = client.post(
        "/api/movies/interact",
        json={"movie_id": 157336, "title": "Interstellar", "action": "watched"},
    )
    assert unauth.status_code == 401

    client.post(
        "/auth/register",
        json={"username": "cinephile", "email": "cine@example.com", "password": "password123"},
    )

    # 1. Add to Wishlist
    r1 = client.post(
        "/api/movies/interact",
        json={"movie_id": 157336, "title": "Interstellar", "action": "wishlist"},
    )
    assert r1.status_code == 200
    assert r1.json()["in_wishlist"] is True
    assert r1.json()["watched"] is False

    # 2. Mark as Liked -> automatically sets watched=True and clears wishlist
    r2 = client.post(
        "/api/movies/interact",
        json={"movie_id": 157336, "title": "Interstellar", "action": "liked"},
    )
    assert r2.status_code == 200
    assert r2.json()["reaction"] == "liked"
    assert r2.json()["watched"] is True
    assert r2.json()["in_wishlist"] is False

    # 3. Mark another movie as Disliked
    r3 = client.post(
        "/api/movies/interact",
        json={"movie_id": 999, "title": "Bad Movie", "action": "disliked"},
    )
    assert r3.status_code == 200
    assert r3.json()["reaction"] == "disliked"
    assert r3.json()["watched"] is True

    # 4. Verify Library tabs show the right movies
    liked_page = client.get("/library?tab=liked")
    assert liked_page.status_code == 200
    assert "Interstellar" in liked_page.text

    disliked_page = client.get("/library?tab=disliked")
    assert disliked_page.status_code == 200
    assert "Bad Movie" in disliked_page.text

    watched_page = client.get("/library?tab=watched")
    assert watched_page.status_code == 200
    assert "Interstellar" in watched_page.text
    assert "Bad Movie" in watched_page.text


def test_for_you_guest_and_activity_profile(client, tmp_path):
    # Guest sees Sign In prompt on /for_you
    guest = client.get("/for_you")
    assert guest.status_code == 200
    assert "Sign in to unlock" in guest.text

    # Verify activity profile records searches, likes, dislikes, wishlist, and exclusions
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from api.config import get_user_activity_profile, record_user_search
    from database.auth import register_user
    from database.models import UserMovieInteraction

    db_file = tmp_path / "activity_test.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, future=True)

    with Session() as db:
        user = register_user(db, "movielover", "lover@example.com", "strongpassword1")
        record_user_search(db, user, "mood", "Cozy", language="Japanese")
        record_user_search(db, user, "genre", "Sci-Fi")
        db.add(UserMovieInteraction(user_id=user.id, movie_id=1, title="Arrival", watched=True, reaction="liked"))
        db.add(UserMovieInteraction(user_id=user.id, movie_id=2, title="Dune", in_wishlist=True))
        db.add(UserMovieInteraction(user_id=user.id, movie_id=3, title="SkipMe", watched=True, reaction="disliked"))
        db.commit()

        profile = get_user_activity_profile(db, user)
        assert profile["excluded_ids"] == {1, 3}
        assert "Arrival" in profile["liked_titles"]
        assert "Dune" in profile["wishlist_titles"]
        assert "SkipMe" in profile["disliked_titles"]
        assert "mood: Cozy" in profile["recent_searches"]
        assert "Japanese" in profile["preferred_languages"]


def test_favicon_meta_and_watch_providers(client):
    home = client.get("/")
    assert home.status_code == 200
    assert 'property="og:title"' in home.text
    assert "Surprise Me" in home.text
    assert "globalSearchInput" in home.text
    assert "loadingOverlay" in home.text

    fav = client.get("/static/favicon.svg")
    assert fav.status_code == 200
    assert "<svg" in fav.text

    from api.services import movie_service

    providers, link = movie_service._extract_watch_providers(
        {
            "results": {
                "US": {
                    "link": "https://www.themoviedb.org/movie/27205/watch",
                    "flatrate": [
                        {"provider_name": "Netflix"},
                        {"provider_name": "Max"},
                    ],
                }
            }
        }
    )
    assert providers == ["Netflix", "Max"]
    assert link == "https://www.themoviedb.org/movie/27205/watch"

    rent_only, _ = movie_service._extract_watch_providers(
        {"results": {"US": {"rent": [{"provider_name": "Apple TV"}]}}}
    )
    assert rent_only == ["Apple TV (Rent)"]


def test_global_search_and_surprise_routes(client, monkeypatch):
    from api.services import movie_service

    # Empty search redirects home
    empty = client.get("/search?q=   ", follow_redirects=False)
    assert empty.status_code == 303
    assert empty.headers["location"] == "/"

    sample_movies = [
        {
            "id": 27205,
            "title": "Inception",
            "overview": "A thief steals corporate secrets through dream-sharing.",
            "release_date": "2010-07-15",
            "vote_average": 8.4,
            "poster_path": "https://image.tmdb.org/t/p/w500/poster.jpg",
            "genre": ["Action", "Science Fiction"],
            "runtime": 148,
            "director": "Christopher Nolan",
            "trailer_link": "https://www.youtube.com/watch?v=YoHD9XEInc0",
            "providers": ["Netflix", "Prime Video"],
            "watch_link": "https://www.themoviedb.org/movie/27205/watch",
        }
    ]

    async def fake_search_enriched(query: str, limit: int = 10):
        return sample_movies

    async def fake_get_by_id(movie_id: int):
        return sample_movies[0] if movie_id == 27205 else None

    async def fake_surprise(vibe: str, profile=None, count: int = 4):
        return sample_movies

    monkeypatch.setattr(movie_service, "search_enriched_movies", fake_search_enriched)
    monkeypatch.setattr(movie_service, "get_movie_by_id", fake_get_by_id)
    monkeypatch.setattr(movie_service, "get_surprise_recommendations", fake_surprise)

    exact_click = client.get("/search?q=Inception&exact_id=27205")
    assert exact_click.status_code == 200
    assert "Selected movie" in exact_click.text
    assert "Inception" in exact_click.text

    search_resp = client.get("/search?q=Inception")
    assert search_resp.status_code == 200
    assert "Exact Match" in search_resp.text
    assert "Netflix" in search_resp.text

    surprise_resp = client.get("/surprise?vibe=Friday+night")
    assert surprise_resp.status_code == 200
    assert "Surprise Picks!" in surprise_resp.text
    assert "Roll Again" in surprise_resp.text
    assert "Prime Video" in surprise_resp.text


def test_search_quality_filtering_and_ranking():
    from api.services import movie_service

    raw = [
        {"id": 1, "title": "Sex on the Beach", "poster_path": "/a.jpg", "overview": "", "vote_count": 0, "popularity": 0.6},
        {"id": 2, "title": "WWF Divas: Sex on the Beach", "poster_path": None, "overview": "", "vote_count": 1, "popularity": 0.06},
        {"id": 3, "title": "The Inbetweeners Movie", "poster_path": "/b.jpg", "overview": "Comedy hit", "vote_count": 1055, "popularity": 2.64},
    ]
    ranked = movie_service._filter_and_rank_search(raw, "sex on the beach", limit=5)
    ids = [m["id"] for m in ranked]
    # Posterless 1-vote stub (id=2) is filtered out, and popular 1055-vote real movie (id=3) ranks #1
    assert 2 not in ids
    assert ids[0] == 3

    # When AI fuzzy resolver identifies "Sex and the City" (id=4) as rank #0, it surfaces to the top
    with_ai = raw + [
        {"id": 4, "title": "Sex and the City", "poster_path": "/c.jpg", "overview": "NYC friends", "vote_count": 4300, "popularity": 22.0}
    ]
    ranked_ai = movie_service._filter_and_rank_search(with_ai, "sex on the beach", limit=5, ai_ranks={4: 0})
    assert ranked_ai[0]["title"] == "Sex and the City"

    # Sub-query generator produces clean relaxed variants without bare stop words like "the"
    subqueries = movie_service._generate_tmdb_subqueries("sex on the beach")
    assert "sex the" in subqueries
    assert "sex" in subqueries
    assert "beach" in subqueries
    assert "the" not in subqueries


def test_security_poster_sanitization_and_bounded_cache(client):
    from api.services import TTLCache

    # 1. Bounded TTLCache evicts oldest entry once max_size is reached
    cache = TTLCache(ttl_seconds=60, max_size=3)
    for i in range(5):
        cache.set(f"k{i}", i)
    assert len(cache._store) == 3
    assert cache.get("k0") is None
    assert cache.get("k4") == 4

    # 2. Malicious poster_path URLs (javascript: or untrusted domain) are stripped to None
    client.post(
        "/auth/register",
        json={"username": "secuser", "email": "sec@example.com", "password": "strongpassword1"},
    )
    bad = client.post(
        "/api/movies/interact",
        json={
            "movie_id": 550,
            "title": "Fight Club",
            "action": "wishlist",
            "poster_path": "javascript:alert(1)",
            "vote_average": 8.4,
        },
    )
    assert bad.status_code == 200
    lib = client.get("/library?tab=wishlist")
    assert "javascript:alert" not in lib.text
    assert "Fight Club" in lib.text
