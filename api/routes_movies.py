"""Movie browsing, search, and AI/TMDb recommendation routes."""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy.orm import Session

from api.config import (
    get_user_activity_profile,
    get_user_interactions_map,
    record_user_search,
    render_page,
)
from api.services import movie_service
from database.auth import get_current_user
from database.db import get_db
from database.models import User

logger = logging.getLogger(__name__)
router = APIRouter(tags=["movies"])


# --- Health & Home ---


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/", response_class=HTMLResponse)
async def index(
    request: Request,
    auth_error: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return render_page(request, db, user, error_message=auth_error)


# --- Live Movie Search ---


@router.get("/api/search")
async def search_movies(q: str = Query("", min_length=1, max_length=100)):
    try:
        return {"results": await movie_service.search_movies(q, limit=8)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/search", response_class=HTMLResponse)
async def search_movies_page(
    request: Request,
    q: str = Query("", max_length=100),
    exact_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    cleaned = q.strip()
    if not cleaned and not exact_id:
        return RedirectResponse(url="/", status_code=303)

    try:
        # 1. User clicked an exact movie from the autocomplete dropdown while typing
        if exact_id:
            selected = await movie_service.get_movie_by_id(exact_id)
            if selected:
                record_user_search(db, user, "search", selected["title"])
                return render_page(
                    request,
                    db,
                    user,
                    movies=[selected],
                    recommendation_type="search",
                    section_title=selected["title"],
                    section_subtitle="Selected movie — hover or tap the card for trailer, streaming platforms, or library actions.",
                )

        # 2. Typed search: exact match if one exists, otherwise 8-10 closest matches via Groq AI
        record_user_search(db, user, "search", cleaned)
        movies = await movie_service.search_enriched_movies(cleaned, limit=10)
        if not movies:
            return render_page(
                request,
                db,
                user,
                recommendation_type="search",
                error_message=f"No movies found matching '{cleaned}'. Try another title.",
            )

        is_fuzzy = any(m.get("smart_match") for m in movies) or len(movies) > 2
        if not is_fuzzy and all(m["title"].strip().lower() == cleaned.lower() for m in movies):
            title = f"Exact Match for '{cleaned}'"
            subtitle = "Found exact title match — hover or tap for trailer, streaming platforms, or library actions."
        else:
            title = f"Closest Matches for '{cleaned}'"
            subtitle = f"Showing {len(movies)} closest matches curated with Groq AI."

        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="search",
            section_title=title,
            section_subtitle=subtitle,
        )
    except Exception as exc:
        logger.exception("Error in search_movies_page")
        return render_page(
            request,
            db,
            user,
            recommendation_type="search",
            error_message=f"Search failed: {exc}",
        )


@router.get("/surprise", response_class=HTMLResponse)
async def surprise_movies(
    request: Request,
    vibe: str = Query("evening movie night", max_length=80),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    clean_vibe = vibe.strip() or "evening movie night"
    profile = get_user_activity_profile(db, user)
    subtitle = f"Rolled for your {clean_vibe} vibe"
    if profile["excluded_ids"]:
        subtitle += f" · {len(profile['excluded_ids'])} watched/disliked excluded"

    try:
        movies = await movie_service.get_surprise_recommendations(clean_vibe, profile, count=4)
        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="surprise",
            section_title="Surprise Picks!",
            section_subtitle=subtitle,
        )
    except Exception as exc:
        logger.exception("Error in surprise_movies")
        return render_page(
            request,
            db,
            user,
            recommendation_type="surprise",
            error_message=f"Could not roll surprise picks: {exc}",
        )


# --- Curated TMDb Lists (Top Rated, Trending, Upcoming) ---


async def _handle_list_route(
    category: str,
    title: str,
    page: int,
    request: Request,
    db: Session,
    user: Optional[User],
):
    try:
        movies = await movie_service.get_movie_list(category, page=page)
    except RuntimeError as exc:
        if "application/json" in request.headers.get("accept", ""):
            raise HTTPException(status_code=503, detail=str(exc))
        return render_page(
            request,
            db,
            user,
            recommendation_type=category,
            section_title=title,
            error_message=str(exc),
        )

    if "application/json" in request.headers.get("accept", ""):
        return JSONResponse({"movies": movies, "interactions": get_user_interactions_map(db, user)})

    return render_page(
        request,
        db,
        user,
        movies=movies,
        recommendation_type=category,
        section_title=title,
    )


@router.get("/top_rated")
async def top_rated_movies(
    request: Request,
    page: int = Query(1, ge=1, le=500),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return await _handle_list_route("top_rated", "Top Rated Movies", page, request, db, user)


@router.get("/trending")
async def trending_movies(
    request: Request,
    page: int = Query(1, ge=1, le=500),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return await _handle_list_route("trending", "Trending Today", page, request, db, user)


@router.get("/upcoming")
async def upcoming_movies(
    request: Request,
    page: int = Query(1, ge=1, le=500),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return await _handle_list_route("upcoming", "Upcoming Movies", page, request, db, user)


@router.get("/for_you", response_class=HTMLResponse)
async def for_you_movies(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    if not user:
        return render_page(
            request,
            db,
            user,
            recommendation_type="for_you",
            section_title="For You",
            section_subtitle="Sign in to unlock a personalized feed tuned to your likes, searches, and wishlist — with watched movies automatically hidden.",
        )

    profile = get_user_activity_profile(db, user)
    parts = []
    if profile["liked_titles"]:
        parts.append(f"{len(profile['liked_titles'])} liked")
    if profile["wishlist_titles"]:
        parts.append(f"{len(profile['wishlist_titles'])} wishlist")
    if profile["recent_searches"]:
        parts.append(f"{len(profile['recent_searches'])} recent searches")
    subtitle = (
        f"Tuned to {', '.join(parts)}"
        if parts
        else "Start liking, wishlisting, or searching movies to sharpen your personal feed"
    )
    if profile["excluded_ids"]:
        subtitle += f" · hiding {len(profile['excluded_ids'])} watched/disliked"

    try:
        movies = await movie_service.get_for_you_recommendations(profile, count=12)
        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="for_you",
            section_title=f"Picked For You, {user.username}",
            section_subtitle=subtitle,
        )
    except Exception as exc:
        logger.exception("Error in for_you")
        return render_page(
            request,
            db,
            user,
            recommendation_type="for_you",
            section_title="For You",
            section_subtitle=subtitle,
            error_message=f"Unable to build your For You feed right now: {exc}",
        )


# --- Recommendation Endpoints ---


@router.get("/content_based", response_class=HTMLResponse)
async def content_based_get(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return render_page(request, db, user, recommendation_type="content_based")


@router.post("/content_based", response_class=HTMLResponse)
async def content_based_post(
    request: Request,
    movie: str = Form(...),
    number: int = Form(8),
    movie_id: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    count = max(1, min(number, 20))
    seed_id = int(movie_id) if (movie_id and movie_id.strip().isdigit()) else None
    record_user_search(db, user, "similar", movie)
    taste_profile = get_user_activity_profile(db, user)
    try:
        seed_title, movies = await movie_service.get_similar_recommendations(
            movie,
            limit=count,
            excluded_ids=taste_profile["excluded_ids"],
            seed_movie_id=seed_id,
        )
        if not seed_title:
            return render_page(
                request,
                db,
                user,
                recommendation_type="content_based",
                error_message=f"Could not find any movie matching '{movie}'. Try another title.",
            )
        if not movies:
            return render_page(
                request,
                db,
                user,
                recommendation_type="content_based",
                error_message=f"No similar recommendations found for '{seed_title}'.",
            )
        matched_note = (
            f"Best match for '{movie.strip()}': {seed_title}"
            if seed_title.strip().lower() != movie.strip().lower()
            else None
        )
        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="content_based",
            section_title=f"Movies Similar to {seed_title}",
            section_subtitle=matched_note,
        )
    except Exception as exc:
        logger.exception("Error in content_based")
        return render_page(
            request,
            db,
            user,
            recommendation_type="content_based",
            error_message=f"Unable to fetch recommendations: {exc}",
        )


@router.get("/genre_based", response_class=HTMLResponse)
async def genre_based_get(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return render_page(request, db, user, recommendation_type="genre_based")


@router.post("/genre_based", response_class=HTMLResponse)
async def genre_based_post(
    request: Request,
    category: str = Form(...),
    number: int = Form(8),
    language: str = Form("Any"),
    era: str = Form("Any"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    record_user_search(db, user, "genre", category, language=language)
    taste_profile = get_user_activity_profile(db, user)
    try:
        movies = await movie_service.get_ai_recommendations(
            "genre",
            category,
            count=number,
            language=language,
            era=era,
            taste_profile=taste_profile,
        )
        lang_suffix = f" ({language})" if language and language != "Any" else ""
        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="genre_based",
            section_title=f"Top {category.strip().title()} Picks{lang_suffix}",
        )
    except Exception as exc:
        logger.exception("Error in genre_based")
        return render_page(
            request,
            db,
            user,
            recommendation_type="genre_based",
            error_message=f"Unable to generate genre recommendations: {exc}",
        )


@router.get("/mood_based", response_class=HTMLResponse)
async def mood_based_get(
    request: Request,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    return render_page(request, db, user, recommendation_type="mood_based")


@router.post("/mood_based", response_class=HTMLResponse)
async def mood_based_post(
    request: Request,
    mood: str = Form(...),
    number: int = Form(8),
    language: str = Form("Any"),
    era: str = Form("Any"),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    record_user_search(db, user, "mood", mood, language=language)
    taste_profile = get_user_activity_profile(db, user)
    try:
        movies = await movie_service.get_ai_recommendations(
            "mood",
            mood,
            count=number,
            language=language,
            era=era,
            taste_profile=taste_profile,
        )
        lang_suffix = f" ({language})" if language and language != "Any" else ""
        return render_page(
            request,
            db,
            user,
            movies=movies,
            recommendation_type="mood_based",
            section_title=f"Movies for a {mood.strip().title()} Mood{lang_suffix}",
        )
    except Exception as exc:
        logger.exception("Error in mood_based")
        return render_page(
            request,
            db,
            user,
            recommendation_type="mood_based",
            error_message=f"Unable to generate mood recommendations: {exc}",
        )
