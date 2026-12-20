"""
Local authentication, movie interaction API, and My Library routes (`api/routes_auth.py`).

Responsibilities:
- Sliding-window IP rate limiting with automatic stale-IP eviction.
- Sign-up (`/auth/register`), sign-in (`/auth/login`), logout (`/auth/logout`), and session check (`/auth/me`).
- Unified movie tagging (`/api/movies/interact`: wishlist, watched, liked, disliked) with input sanitization.
- Tabbed My Library page (`/library?tab=...`) and backwards-compatible `/watchlist` endpoints.
"""

import time
from collections import defaultdict
from typing import Literal, Optional
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from api.config import render_page
from database.auth import (
    LoginRequest,
    RegisterRequest,
    authenticate_user,
    get_current_user,
    register_user,
    require_user,
)
from database.db import get_db
from database.models import User, UserMovieInteraction

router = APIRouter(tags=["auth", "library"])

# --- 1. Bounded Sliding-Window Auth Rate Limiter ---
_AUTH_WINDOW_SECONDS = 60
_AUTH_MAX_ATTEMPTS = 20
_AUTH_MAX_TRACKED_IPS = 1000
_auth_attempts: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(request: Request) -> None:
    """Block brute-force auth bursts (>20 attempts/min per IP) and prune expired IP buckets."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()

    if len(_auth_attempts) > _AUTH_MAX_TRACKED_IPS:
        stale_ips = [
            ip
            for ip, stamps in _auth_attempts.items()
            if not stamps or (now - stamps[-1]) >= _AUTH_WINDOW_SECONDS
        ]
        for ip in stale_ips:
            _auth_attempts.pop(ip, None)

    recent = [t for t in _auth_attempts[client_ip] if now - t < _AUTH_WINDOW_SECONDS]
    if len(recent) >= _AUTH_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many authentication attempts. Please wait a minute and try again.",
        )
    recent.append(now)
    _auth_attempts[client_ip] = recent


# --- 2. Request Schemas (with strict URL & field validation) ---


def _sanitize_poster_url(v: Optional[str]) -> Optional[str]:
    """Only allow official TMDb HTTPS poster URLs to prevent stored tracking/protocol injection."""
    if not v:
        return None
    cleaned = v.strip()
    if cleaned.startswith("https://image.tmdb.org/"):
        return cleaned[:500]
    return None


class WatchlistPayload(BaseModel):
    movie_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=255)
    poster_path: Optional[str] = None
    vote_average: Optional[float] = Field(None, ge=0.0, le=10.0)
    release_date: Optional[str] = Field(None, max_length=20)

    _check_poster = field_validator("poster_path")(_sanitize_poster_url)


class MovieInteractionPayload(BaseModel):
    movie_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=255)
    action: Literal["wishlist", "watched", "liked", "disliked"]
    poster_path: Optional[str] = None
    vote_average: Optional[float] = Field(None, ge=0.0, le=10.0)
    release_date: Optional[str] = Field(None, max_length=20)

    _check_poster = field_validator("poster_path")(_sanitize_poster_url)


# --- 3. Local Authentication Endpoints ---


@router.post("/auth/register", status_code=status.HTTP_201_CREATED)
async def auth_register(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    _check_rate_limit(request)
    try:
        user = register_user(db, payload.username, str(payload.email), payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    request.session["user_id"] = user.id
    request.session["username"] = user.username
    return {"user": {"id": user.id, "username": user.username, "email": user.email}}


@router.post("/auth/login")
async def auth_login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    _check_rate_limit(request)
    user = authenticate_user(db, payload.username, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
        )

    request.session["user_id"] = user.id
    request.session["username"] = user.username
    return {"user": {"id": user.id, "username": user.username, "email": user.email}}


@router.post("/auth/logout")
async def auth_logout(request: Request):
    request.session.clear()
    if "application/json" in request.headers.get("accept", ""):
        return {"ok": True}
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/auth/me")
async def auth_me(user: Optional[User] = Depends(get_current_user)):
    if not user:
        return {"authenticated": False, "user": None}
    return {
        "authenticated": True,
        "user": {"id": user.id, "username": user.username, "email": user.email},
    }


# --- 4. My Library (Wishlist, Watched, Liked, Not Liked) ---


def _render_library(request: Request, db: Session, user: User, tab: str):
    all_rows = (
        db.query(UserMovieInteraction)
        .filter(UserMovieInteraction.user_id == user.id)
        .order_by(UserMovieInteraction.updated_at.desc())
        .all()
    )

    counts = {
        "wishlist": sum(1 for r in all_rows if r.in_wishlist),
        "watched": sum(1 for r in all_rows if r.watched),
        "liked": sum(1 for r in all_rows if r.reaction == "liked"),
        "disliked": sum(1 for r in all_rows if r.reaction == "disliked"),
    }

    tab_filters = {
        "wishlist": lambda r: r.in_wishlist,
        "watched": lambda r: r.watched,
        "liked": lambda r: r.reaction == "liked",
        "disliked": lambda r: r.reaction == "disliked",
    }
    tab_titles = {
        "wishlist": f"{user.username}'s Wishlist",
        "watched": f"{user.username}'s Watched Movies",
        "liked": f"{user.username}'s Liked Movies",
        "disliked": f"{user.username}'s Not Liked Movies",
    }
    selected_tab = tab if tab in tab_filters else "wishlist"
    filtered = [r for r in all_rows if tab_filters[selected_tab](r)]

    movies = [
        {
            "id": item.movie_id,
            "title": item.title,
            "poster_path": item.poster_path,
            "vote_average": item.vote_average or 0.0,
            "release_date": item.release_date or "",
            "overview": "Saved in your personal library.",
            "genre": [],
            "runtime": None,
            "director": "N/A",
            "trailer_link": None,
            "trailer_search_link": (
                "https://www.youtube.com/results?search_query="
                + quote_plus(f"{item.title} {(item.release_date or '')[:4]} official trailer".strip())
            ),
            "providers": [],
            "watch_link": None,
        }
        for item in filtered
    ]

    return render_page(
        request,
        db,
        user,
        movies=movies,
        recommendation_type="library",
        section_title=tab_titles[selected_tab],
        library_tab=selected_tab,
        library_counts=counts,
    )


@router.get("/library", response_class=HTMLResponse)
async def library_page(
    request: Request,
    tab: str = Query("wishlist"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    if not user:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    return _render_library(request, db, user, tab)


@router.get("/watchlist", response_class=HTMLResponse)
async def watchlist_page(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    if not user:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    return _render_library(request, db, user, "wishlist")


# --- 5. Unified Movie Interaction API ---


@router.post("/api/movies/interact")
async def interact_movie(
    payload: MovieInteractionPayload,
    db: Session = Depends(get_db),
    user: User = Depends(require_user),
):
    row = (
        db.query(UserMovieInteraction)
        .filter(
            UserMovieInteraction.user_id == user.id,
            UserMovieInteraction.movie_id == payload.movie_id,
        )
        .first()
    )

    if not row:
        row = UserMovieInteraction(
            user_id=user.id,
            movie_id=payload.movie_id,
            title=payload.title.strip(),
            poster_path=payload.poster_path,
            vote_average=payload.vote_average,
            release_date=payload.release_date,
        )
        db.add(row)
    else:
        row.title = payload.title.strip()
        if payload.poster_path:
            row.poster_path = payload.poster_path
        if payload.vote_average is not None:
            row.vote_average = payload.vote_average
        if payload.release_date:
            row.release_date = payload.release_date

    message = ""
    if payload.action == "wishlist":
        row.in_wishlist = not row.in_wishlist
        message = f"Added '{row.title}' to Wishlist." if row.in_wishlist else f"Removed '{row.title}' from Wishlist."
    elif payload.action == "watched":
        row.watched = not row.watched
        if row.watched:
            row.in_wishlist = False
            message = f"Marked '{row.title}' as Watched — hidden from future recommendations."
        else:
            message = f"Unmarked '{row.title}' as Watched."
    elif payload.action == "liked":
        if row.reaction == "liked":
            row.reaction = None
            message = f"Removed Like from '{row.title}'."
        else:
            row.reaction = "liked"
            row.watched = True
            row.in_wishlist = False
            message = f"Liked '{row.title}'! Your For You feed will learn from this."
    elif payload.action == "disliked":
        if row.reaction == "disliked":
            row.reaction = None
            message = f"Removed Not Liked from '{row.title}'."
        else:
            row.reaction = "disliked"
            row.watched = True
            row.in_wishlist = False
            message = f"Marked '{row.title}' as Not Liked — we won't recommend it again."

    state = {
        "movie_id": row.movie_id,
        "in_wishlist": bool(row.in_wishlist),
        "watched": bool(row.watched),
        "reaction": row.reaction,
        "message": message,
    }

    # Remove empty rows when all tags are toggled off
    if not row.in_wishlist and not row.watched and row.reaction is None:
        if row.id is not None:
            db.delete(row)
        else:
            db.expunge(row)

    db.commit()
    return state


# --- 6. Backwards-Compatible Watchlist Endpoints ---


@router.post("/api/watchlist", status_code=status.HTTP_201_CREATED)
async def add_to_watchlist(
    payload: WatchlistPayload,
    db: Session = Depends(get_db),
    user: User = Depends(require_user),
):
    row = (
        db.query(UserMovieInteraction)
        .filter(
            UserMovieInteraction.user_id == user.id,
            UserMovieInteraction.movie_id == payload.movie_id,
        )
        .first()
    )
    if not row:
        row = UserMovieInteraction(
            user_id=user.id,
            movie_id=payload.movie_id,
            title=payload.title.strip(),
            poster_path=payload.poster_path,
            vote_average=payload.vote_average,
            release_date=payload.release_date,
            in_wishlist=True,
        )
        db.add(row)
    else:
        row.in_wishlist = True
    db.commit()
    return {"saved": True, "movie_id": payload.movie_id}


@router.delete("/api/watchlist/{movie_id}")
async def remove_from_watchlist(
    movie_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_user),
):
    row = (
        db.query(UserMovieInteraction)
        .filter(
            UserMovieInteraction.user_id == user.id,
            UserMovieInteraction.movie_id == movie_id,
        )
        .first()
    )
    if row:
        row.in_wishlist = False
        if not row.watched and row.reaction is None:
            db.delete(row)
        db.commit()
    return {"saved": False, "movie_id": movie_id}
