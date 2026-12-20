"""
Optional social OAuth 2.0 / OIDC login routes (`api/oauth.py`).

Supports Google, Yahoo, and Apple Sign-In with CSRF `state` verification.
Providers whose client credentials are unset in `.env` are automatically hidden in the UI.
"""

import base64
import json
import logging
import os
import secrets
from urllib.parse import quote, urlencode

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from database.auth import get_or_create_oauth_user
from database.db import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth/oauth", tags=["oauth"])


def _callback_url(request: Request, provider: str) -> str:
    base = os.getenv("APP_BASE_URL")
    if base:
        return f"{base.rstrip('/')}/auth/oauth/{provider}/callback"
    return str(request.url_for(f"oauth_{provider}_callback"))


def _error_redirect(message: str) -> RedirectResponse:
    return RedirectResponse(url=f"/?auth_error={quote(message)}", status_code=303)


def _decode_jwt_payload(id_token: str) -> dict:
    """Safely decode the payload of an OIDC id_token received over HTTPS from the token endpoint."""
    try:
        parts = id_token.split(".")
        if len(parts) < 2:
            return {}
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        data = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_configured_providers() -> dict[str, bool]:
    return {
        "google": bool(os.getenv("GOOGLE_CLIENT_ID") and os.getenv("GOOGLE_CLIENT_SECRET")),
        "yahoo": bool(os.getenv("YAHOO_CLIENT_ID") and os.getenv("YAHOO_CLIENT_SECRET")),
        "apple": bool(os.getenv("APPLE_CLIENT_ID") and os.getenv("APPLE_CLIENT_SECRET")),
    }


# ---------------- Google OAuth ----------------


@router.get("/google")
async def oauth_google_start(request: Request):
    client_id = os.getenv("GOOGLE_CLIENT_ID")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
    if not client_id or not client_secret:
        return _error_redirect("Google Sign-In is not configured yet (set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET).")

    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    params = urlencode(
        {
            "client_id": client_id,
            "redirect_uri": _callback_url(request, "google"),
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "online",
            "prompt": "select_account",
        }
    )
    return RedirectResponse(url=f"https://accounts.google.com/o/oauth2/v2/auth?{params}", status_code=302)


@router.get("/google/callback", name="oauth_google_callback")
async def oauth_google_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
    db: Session = Depends(get_db),
):
    if error:
        return _error_redirect(f"Google Sign-In cancelled or failed: {error}")
    expected_state = request.session.pop("oauth_state", None)
    if not state or state != expected_state:
        return _error_redirect("Invalid OAuth state. Please try again.")

    client_id = os.getenv("GOOGLE_CLIENT_ID", "")
    client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "")
    async with httpx.AsyncClient(timeout=10.0) as client:
        token_resp = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": _callback_url(request, "google"),
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            return _error_redirect("Failed to verify Google login.")
        access_token = token_resp.json().get("access_token")

        user_resp = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if user_resp.status_code != 200:
            return _error_redirect("Failed to fetch Google profile.")
        info = user_resp.json()

    email = info.get("email")
    if not email or not info.get("email_verified", True):
        return _error_redirect("A verified Google email is required.")

    try:
        user = get_or_create_oauth_user(
            db,
            provider="google",
            provider_id=str(info["sub"]),
            email=email,
            display_name=info.get("name"),
        )
    except ValueError as exc:
        return _error_redirect(str(exc))

    request.session["user_id"] = user.id
    request.session["username"] = user.username
    return RedirectResponse(url="/", status_code=303)


# ---------------- Yahoo OAuth ----------------


@router.get("/yahoo")
async def oauth_yahoo_start(request: Request):
    client_id = os.getenv("YAHOO_CLIENT_ID")
    client_secret = os.getenv("YAHOO_CLIENT_SECRET")
    if not client_id or not client_secret:
        return _error_redirect("Yahoo Sign-In is not configured yet (set YAHOO_CLIENT_ID and YAHOO_CLIENT_SECRET).")

    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    params = urlencode(
        {
            "client_id": client_id,
            "redirect_uri": _callback_url(request, "yahoo"),
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
        }
    )
    return RedirectResponse(url=f"https://api.login.yahoo.com/oauth2/request_auth?{params}", status_code=302)


@router.get("/yahoo/callback", name="oauth_yahoo_callback")
async def oauth_yahoo_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
    db: Session = Depends(get_db),
):
    if error:
        return _error_redirect(f"Yahoo Sign-In cancelled or failed: {error}")
    expected_state = request.session.pop("oauth_state", None)
    if not state or state != expected_state:
        return _error_redirect("Invalid OAuth state. Please try again.")

    client_id = os.getenv("YAHOO_CLIENT_ID", "")
    client_secret = os.getenv("YAHOO_CLIENT_SECRET", "")
    async with httpx.AsyncClient(timeout=10.0) as client:
        token_resp = await client.post(
            "https://api.login.yahoo.com/oauth2/get_token",
            data={
                "code": code,
                "redirect_uri": _callback_url(request, "yahoo"),
                "grant_type": "authorization_code",
            },
            auth=(client_id, client_secret),
        )
        if token_resp.status_code != 200:
            return _error_redirect("Failed to verify Yahoo login.")
        access_token = token_resp.json().get("access_token")

        user_resp = await client.get(
            "https://api.login.yahoo.com/openid/v1/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if user_resp.status_code != 200:
            return _error_redirect("Failed to fetch Yahoo profile.")
        info = user_resp.json()

    email = info.get("email")
    if not email:
        return _error_redirect("A verified Yahoo email is required.")

    try:
        user = get_or_create_oauth_user(
            db,
            provider="yahoo",
            provider_id=str(info["sub"]),
            email=email,
            display_name=info.get("name") or info.get("nickname"),
        )
    except ValueError as exc:
        return _error_redirect(str(exc))

    request.session["user_id"] = user.id
    request.session["username"] = user.username
    return RedirectResponse(url="/", status_code=303)


# ---------------- Apple Sign In ----------------


@router.get("/apple")
async def oauth_apple_start(request: Request):
    client_id = os.getenv("APPLE_CLIENT_ID")
    client_secret = os.getenv("APPLE_CLIENT_SECRET")
    if not client_id or not client_secret:
        return _error_redirect("Apple Sign-In is not configured yet (set APPLE_CLIENT_ID and APPLE_CLIENT_SECRET).")

    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    params = urlencode(
        {
            "client_id": client_id,
            "redirect_uri": _callback_url(request, "apple"),
            "response_type": "code",
            "response_mode": "form_post",
            "scope": "name email",
            "state": state,
        }
    )
    return RedirectResponse(url=f"https://appleid.apple.com/auth/authorize?{params}", status_code=302)


@router.post("/apple/callback", name="oauth_apple_callback")
async def oauth_apple_callback(request: Request, db: Session = Depends(get_db)):
    form = await request.form()
    if form.get("error"):
        return _error_redirect(f"Apple Sign-In cancelled or failed: {form.get('error')}")

    state = str(form.get("state", ""))
    expected_state = request.session.pop("oauth_state", None)
    if not state or state != expected_state:
        return _error_redirect("Invalid OAuth state. Please try again.")

    code = str(form.get("code", ""))
    client_id = os.getenv("APPLE_CLIENT_ID", "")
    client_secret = os.getenv("APPLE_CLIENT_SECRET", "")

    async with httpx.AsyncClient(timeout=10.0) as client:
        token_resp = await client.post(
            "https://appleid.apple.com/auth/token",
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": _callback_url(request, "apple"),
            },
        )
        if token_resp.status_code != 200:
            return _error_redirect("Failed to verify Apple login.")
        id_token = token_resp.json().get("id_token", "")

    claims = _decode_jwt_payload(id_token)
    email = claims.get("email")
    sub = claims.get("sub")
    if not email or not sub:
        return _error_redirect("Apple did not return a verified email address.")

    display_name = None
    raw_user = form.get("user")
    if raw_user:
        try:
            user_obj = json.loads(str(raw_user))
            name_obj = user_obj.get("name", {})
            display_name = f"{name_obj.get('firstName', '')} {name_obj.get('lastName', '')}".strip() or None
        except Exception:
            pass

    try:
        user = get_or_create_oauth_user(
            db,
            provider="apple",
            provider_id=str(sub),
            email=email,
            display_name=display_name,
        )
    except ValueError as exc:
        return _error_redirect(str(exc))

    request.session["user_id"] = user.id
    request.session["username"] = user.username
    return RedirectResponse(url="/", status_code=303)
