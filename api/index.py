"""
FastAPI application entrypoint (`api/index.py`).

Responsibilities:
1. Manage startup/shutdown lifecycle (initialize DB tables, close shared HTTP pool).
2. Attach security response headers and signed HTTP-only session cookies.
3. Mount static assets (`/static`) and wire modular route routers.
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from api.config import STATIC_DIR, get_session_secret
from api.oauth import router as oauth_router
from api.routes_auth import router as auth_router
from api.routes_movies import router as movies_router
from api.services import movie_service
from database.db import init_db

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database schema on boot and cleanly close HTTP connections on shutdown."""
    init_db()
    try:
        yield
    finally:
        await movie_service.aclose()


app = FastAPI(title="Mood Flicks", version="2.1.0", lifespan=lifespan)


# --- 1. Security Headers Middleware ---
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    return response


# --- 2. Signed HTTP-Only Session Cookie Middleware ---
app.add_middleware(
    SessionMiddleware,
    secret_key=get_session_secret(),
    session_cookie="moodflicks_session",
    max_age=60 * 60 * 24 * 7,  # 7 days
    same_site="lax",
    https_only=os.getenv("COOKIE_SECURE", "false").lower() == "true",
)


# --- 3. Static Assets & Modular Routers ---
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(movies_router)
app.include_router(auth_router)
app.include_router(oauth_router)
