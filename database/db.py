"""
Database engine, session factory, and schema bootstrap (`database/db.py`).

Defaults to a local SQLite database (`moodflicks.db`) and automatically normalizes
`postgres://` URLs to `postgresql://` for seamless cloud PostgreSQL deployments.
"""

import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

_raw_db_url = os.getenv("DATABASE_URL", "sqlite:///./moodflicks.db")
# Normalize legacy postgres:// scheme used by some cloud hosts for SQLAlchemy 2.0
DATABASE_URL = (
    _raw_db_url.replace("postgres://", "postgresql://", 1)
    if _raw_db_url.startswith("postgres://")
    else _raw_db_url
)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all database tables and apply lightweight SQLite column migrations."""
    from database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)

    if DATABASE_URL.startswith("sqlite"):
        with engine.begin() as conn:
            cols = {row[1] for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()}
            if "auth_provider" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN auth_provider VARCHAR(30) NOT NULL DEFAULT 'local'"))
            if "provider_id" not in cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN provider_id VARCHAR(255)"))
