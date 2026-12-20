"""
Shared application configuration & user activity helpers (`api/config.py`).

Responsibilities:
- Load `.env` configuration and locate `templates/` and `static/` folders.
- Record and prune user search history (`record_user_search`).
- Build a user's interaction map and taste/exclusion profile for AI recommendations.
- Provide `render_page()` so every HTML route injects consistent template context.
"""

import logging
import os
import secrets
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Request
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from database.models import User, UserMovieInteraction, UserSearchHistory

# --- Paths & Templates ---
API_DIR = Path(__file__).resolve().parent
ROOT_DIR = API_DIR.parent
STATIC_DIR = API_DIR / "static"
TEMPLATES_DIR = API_DIR / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)
logger = logging.getLogger(__name__)

_MAX_SEARCH_HISTORY_PER_USER = 30


def get_session_secret() -> str:
    """Return configured session secret or generate an ephemeral per-process fallback."""
    secret = os.getenv("SESSION_SECRET") or os.getenv("FLASK_SECRET_KEY")
    if not secret:
        secret = secrets.token_urlsafe(32)
        logger.warning("SESSION_SECRET is not set; using an ephemeral per-process secret.")
    return secret


def record_user_search(
    db: Session,
    user: Optional[User],
    mode: str,
    query: str,
    language: Optional[str] = None,
) -> None:
    """Save a logged-in user's recent search and prune older entries beyond 30 rows."""
    if not user or not query.strip():
        return
    entry = UserSearchHistory(
        user_id=user.id,
        mode=mode,
        query=query.strip()[:120],
        language=language if language and language != "Any" else None,
    )
    db.add(entry)
    db.flush()

    stale_ids = [
        row[0]
        for row in (
            db.query(UserSearchHistory.id)
            .filter(UserSearchHistory.user_id == user.id)
            .order_by(UserSearchHistory.id.desc())
            .offset(_MAX_SEARCH_HISTORY_PER_USER)
            .all()
        )
    ]
    if stale_ids:
        db.query(UserSearchHistory).filter(UserSearchHistory.id.in_(stale_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def get_user_interactions_map(db: Session, user: Optional[User]) -> dict[int, dict]:
    """Return `{movie_id: {in_wishlist, watched, reaction}}` for rendering card badges."""
    if not user:
        return {}
    rows = db.query(UserMovieInteraction).filter(UserMovieInteraction.user_id == user.id).all()
    return {
        row.movie_id: {
            "in_wishlist": bool(row.in_wishlist),
            "watched": bool(row.watched),
            "reaction": row.reaction,
        }
        for row in rows
    }


def get_user_activity_profile(db: Session, user: Optional[User]) -> dict:
    """Summarize watched/disliked exclusions, likes, wishlist, and recent searches."""
    if not user:
        return {
            "excluded_ids": set(),
            "excluded_titles": [],
            "liked_titles": [],
            "disliked_titles": [],
            "wishlist_titles": [],
            "recent_searches": [],
            "preferred_languages": [],
        }

    rows = (
        db.query(UserMovieInteraction)
        .filter(UserMovieInteraction.user_id == user.id)
        .order_by(UserMovieInteraction.updated_at.desc())
        .all()
    )
    excluded_ids: set[int] = set()
    excluded_titles: list[str] = []
    liked_titles: list[str] = []
    disliked_titles: list[str] = []
    wishlist_titles: list[str] = []

    for row in rows:
        if row.watched or row.reaction == "disliked":
            excluded_ids.add(row.movie_id)
            excluded_titles.append(row.title)
        if row.reaction == "liked":
            liked_titles.append(row.title)
        elif row.reaction == "disliked":
            disliked_titles.append(row.title)
        if row.in_wishlist:
            wishlist_titles.append(row.title)

    search_rows = (
        db.query(UserSearchHistory)
        .filter(UserSearchHistory.user_id == user.id)
        .order_by(UserSearchHistory.id.desc())
        .limit(12)
        .all()
    )
    recent_searches = [f"{s.mode}: {s.query}" for s in search_rows]
    preferred_languages = list(dict.fromkeys(s.language for s in search_rows if s.language))

    return {
        "excluded_ids": excluded_ids,
        "excluded_titles": excluded_titles,
        "liked_titles": liked_titles,
        "disliked_titles": disliked_titles,
        "wishlist_titles": wishlist_titles,
        "recent_searches": recent_searches,
        "preferred_languages": preferred_languages,
    }


def render_page(
    request: Request,
    db: Session,
    user: Optional[User],
    *,
    movies: Optional[list[dict]] = None,
    recommendation_type: Optional[str] = None,
    section_title: str = "Recommended Movies",
    section_subtitle: Optional[str] = None,
    error_message: Optional[str] = None,
    library_tab: Optional[str] = None,
    library_counts: Optional[dict[str, int]] = None,
):
    """Render `index.html` with uniform user, interaction, and OAuth provider state."""
    from api.oauth import get_configured_providers

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "movies": movies,
            "recommendation_type": recommendation_type,
            "section_title": section_title,
            "section_subtitle": section_subtitle,
            "error_message": error_message,
            "username": user.username if user else None,
            "interactions": get_user_interactions_map(db, user),
            "library_tab": library_tab,
            "library_counts": library_counts or {},
            "oauth_providers": get_configured_providers(),
        },
    )
