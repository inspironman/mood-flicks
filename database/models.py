"""SQLAlchemy ORM models for users, movie interactions, and search history."""

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database.db import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(120), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=True)
    auth_provider = Column(String(30), nullable=False, default="local")
    provider_id = Column(String(255), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    interactions = relationship(
        "UserMovieInteraction",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    searches = relationship(
        "UserSearchHistory",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class UserMovieInteraction(Base):
    """Tracks a user's wishlist, watched status, and like/dislike reaction for a movie."""

    __tablename__ = "user_movie_interactions"
    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_user_movie_interaction"),)

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    movie_id = Column(Integer, nullable=False, index=True)
    title = Column(String(255), nullable=False)
    poster_path = Column(String(500), nullable=True)
    vote_average = Column(Float, nullable=True)
    release_date = Column(String(20), nullable=True)

    in_wishlist = Column(Boolean, nullable=False, default=False)
    watched = Column(Boolean, nullable=False, default=False)
    reaction = Column(String(16), nullable=True)  # "liked" | "disliked" | None

    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    user = relationship("User", back_populates="interactions")


class UserSearchHistory(Base):
    """Records a user's recent recommendation searches to power the For You feed."""

    __tablename__ = "user_search_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    mode = Column(String(24), nullable=False)  # "similar" | "genre" | "mood"
    query = Column(String(120), nullable=False)
    language = Column(String(32), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)

    user = relationship("User", back_populates="searches")
