"""
Authentication, email verification, and password security (`database/auth.py`).

Responsibilities:
- Block disposable/temporary email providers and verify domain DNS MX records.
- Hash and verify passwords with `bcrypt`.
- Manage local user registration/login and OAuth account linking.
- Provide FastAPI `get_current_user` and `require_user` session dependencies.
"""

import os
import re
import secrets
from typing import Optional

import bcrypt
import dns.exception
import dns.resolver
from fastapi import Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, field_validator
from sqlalchemy import or_
from sqlalchemy.orm import Session

from database.db import get_db
from database.models import User

# Comprehensive blocklist of common disposable / temporary email domains
DISPOSABLE_EMAIL_DOMAINS = {
    "10minutemail.com",
    "10minutemail.net",
    "20minutemail.com",
    "burnermail.io",
    "discard.email",
    "dispostable.com",
    "dropmail.me",
    "emailondeck.com",
    "fakeinbox.com",
    "getairmail.com",
    "getnada.com",
    "grr.la",
    "guerrillamail.biz",
    "guerrillamail.com",
    "guerrillamail.de",
    "guerrillamail.info",
    "guerrillamail.net",
    "guerrillamail.org",
    "harakirimail.com",
    "inboxkitten.com",
    "jetable.org",
    "mailcatch.com",
    "maildrop.cc",
    "mailinator.com",
    "mailinator.net",
    "mailnesia.com",
    "mintemail.com",
    "mohmal.com",
    "mytemp.email",
    "nada.email",
    "sharklasers.com",
    "spam4.me",
    "spamgourmet.com",
    "temp-mail.io",
    "temp-mail.org",
    "tempail.com",
    "tempmail.com",
    "tempmail.dev",
    "tempmail.net",
    "tempmailo.com",
    "throwawaymail.com",
    "tmpmail.net",
    "tmpmail.org",
    "trashmail.com",
    "trashmail.net",
    "yopmail.com",
    "yopmail.fr",
    "yopmail.net",
}


def is_disposable_email(email: str) -> bool:
    """Return True if the email domain (or any parent domain) is a known temporary email provider."""
    domain = email.strip().lower().split("@")[-1]
    parts = domain.split(".")
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        if candidate in DISPOSABLE_EMAIL_DOMAINS:
            return True
    return False


def has_valid_mx_record(email: str) -> bool:
    """Verify the email domain has MX records (rejects fake/nonexistent domains)."""
    if os.getenv("VERIFY_EMAIL_MX", "true").lower() != "true":
        return True
    domain = email.strip().lower().split("@")[-1]
    try:
        answers = dns.resolver.resolve(domain, "MX", lifetime=3.0)
        for rdata in answers:
            # Null MX (RFC 7505) has exchange "."
            if str(rdata.exchange).strip() != ".":
                return True
        return False
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer, dns.resolver.NoNameservers):
        return False
    except dns.exception.DNSException:
        # Network/timeout issues (e.g. offline dev): fall back to blocklist check
        return True


def validate_legit_email(email: str) -> str:
    normalized = email.strip().lower()
    if is_disposable_email(normalized):
        raise ValueError("Temporary or disposable email addresses are not allowed. Please use a real email.")
    if not has_valid_mx_record(normalized):
        raise ValueError("This email domain cannot receive mail. Please use a valid email address.")
    return normalized


class RegisterRequest(BaseModel):
    username: str
    email: EmailStr
    password: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        v = v.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,30}", v):
            raise ValueError("Username must be 3-30 characters (letters, numbers, _ or -).")
        return v

    @field_validator("email")
    @classmethod
    def validate_email_legit(cls, v: EmailStr) -> str:
        return validate_legit_email(str(v))

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 bytes.")
        return v


class LoginRequest(BaseModel):
    username: str
    password: str


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def register_user(db: Session, username: str, email: str, password: str) -> User:
    normalized_email = validate_legit_email(email)
    normalized_username = username.strip()

    existing = (
        db.query(User)
        .filter(or_(User.username == normalized_username, User.email == normalized_email))
        .first()
    )
    if existing:
        if existing.username == normalized_username:
            raise ValueError("Username is already taken.")
        raise ValueError("An account with this email already exists.")

    user = User(
        username=normalized_username,
        email=normalized_email,
        password_hash=hash_password(password),
        auth_provider="local",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_user(db: Session, username_or_email: str, password: str) -> Optional[User]:
    identifier = username_or_email.strip()
    user = (
        db.query(User)
        .filter(or_(User.username == identifier, User.email == identifier.lower()))
        .first()
    )
    if not user or not user.password_hash or not verify_password(password, user.password_hash):
        return None
    return user


def _unique_username(db: Session, base: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", base).strip("_") or "moviefan"
    cleaned = cleaned[:24]
    if len(cleaned) < 3:
        cleaned = f"{cleaned}_user"
    candidate = cleaned
    while db.query(User).filter(User.username == candidate).first():
        candidate = f"{cleaned[:20]}_{secrets.randbelow(9000) + 1000}"
    return candidate


def get_or_create_oauth_user(
    db: Session,
    provider: str,
    provider_id: str,
    email: str,
    display_name: Optional[str] = None,
) -> User:
    normalized_email = validate_legit_email(email)

    user = (
        db.query(User)
        .filter(User.auth_provider == provider, User.provider_id == provider_id)
        .first()
    )
    if user:
        return user

    user_by_email = db.query(User).filter(User.email == normalized_email).first()
    if user_by_email:
        # Link OAuth provider to existing verified email account
        if not user_by_email.provider_id:
            user_by_email.auth_provider = provider
            user_by_email.provider_id = provider_id
            db.commit()
            db.refresh(user_by_email)
        return user_by_email

    base_name = display_name or normalized_email.split("@")[0]
    username = _unique_username(db, base_name)
    user = User(
        username=username,
        email=normalized_email,
        password_hash=None,
        auth_provider=provider,
        provider_id=provider_id,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_current_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return user
