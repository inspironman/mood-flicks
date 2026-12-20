# [Mood Flicks](https://mood-flicks-983013978111.europe-west8.run.app/)

**Live app:** [Mood Flicks](https://mood-flicks-983013978111.europe-west8.run.app/)

**Mood Flicks** is an AI- and mood-driven movie discovery web application built with **FastAPI**, **SQLite / SQLAlchemy**, **Groq AI**, and the **TMDb live catalog**.

---

## Features

- **Mood-Based & Genre-Based AI Curation**: Powered by **Groq AI** with language (`English`, `Hindi`, `Korean`, `Japanese`, `Spanish`, `French`, `German`, `Italian`) and style/era (`Hidden Gems`, `Recent 2020+`, `Modern Classics`) filters.
- **Similar Movies & Global Quick Search**: Live TMDb search autocomplete and collaborative/content-based similar-film discovery across the full TMDb catalog.
- **Personalized "For You" Feed**: Synthesizes your **Liked**, **Not Liked**, **Wishlist**, and **Recent Searches** while strictly excluding movies you have already watched.
- **One-Click "Surprise Me"**: Rolls instant unwatched movie gems matched to your local time of day and day of week.
- **"Where to Watch" & Trailers**: Displays streaming/rental availability badges (via TMDb Watch Providers) alongside YouTube trailers, runtime, genres, and directors.
- **My Library & Smart Exclusions**: Tag any film as **Wishlist**, **Watched**, **Like**, or **Nope (Not Liked)** — plus a **Hide Watched** toggle on Top Rated, Trending, and Upcoming charts.
- **Secure Authentication**:
  - `bcrypt` password hashing, signed `HttpOnly` session cookies, sliding-window IP rate limiting, and security headers.
  - Disposable/temporary email blocking + DNS MX verification.
  - Optional OAuth 2.0 Sign-In for **Google**, **Yahoo**, and **Apple** (auto-hidden until configured).

---

## Project Structure

```text
├── api/
│   ├── index.py          # FastAPI entrypoint, middleware & router wiring
│   ├── config.py         # Env config, templates, activity & taste helpers
│   ├── services.py       # Async TMDb + Groq AI service & TTL metadata cache
│   ├── routes_movies.py  # Home, For You, Surprise Me, Search & chart routes
│   ├── routes_auth.py    # Local auth, My Library & movie interaction API
│   ├── oauth.py          # Optional Google, Yahoo & Apple OAuth 2.0 routes
│   ├── static/           # Custom dark-gold CSS, SVG favicon & mascot videos
│   └── templates/        # Responsive Bootstrap 5 Jinja2 frontend
├── database/
│   ├── db.py             # SQLAlchemy engine/session (SQLite default, Postgres-ready)
│   ├── models.py         # User, UserMovieInteraction & UserSearchHistory models
│   └── auth.py           # Password hashing, disposable email & MX validation
├── tests/
│   └── test_app.py       # Pytest suite covering auth, library, exclusions & UI
├── Dockerfile            # Production Python 3.12 + Gunicorn/Uvicorn image
├── docker-compose.yml    # Local Docker setup with persistent SQLite volume
├── requirements.txt      # Minimal runtime & test dependencies
└── .env.example          # Environment variable template
```

---

## Local Setup

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   Copy `.env.example` to `.env` and fill in your API keys:
   ```env
   TMDB_API_KEY=your_tmdb_api_key
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   WATCH_REGION=US
   SESSION_SECRET=replace_with_a_long_random_secret
   ```

4. **Run the development server**:
   ```bash
   uvicorn api.index:app --reload --port 8080
   ```
   Open **http://127.0.0.1:8080**.

5. **Run tests**:
   ```bash
   pytest -v
   ```

---

## Deployment

The included `Dockerfile` runs FastAPI behind `gunicorn` with `UvicornWorker` and binds to `0.0.0.0:${PORT:-8080}`:

- **DigitalOcean / VPS / Fly.io / Railway (with persistent volume)**:
  - Mount a persistent volume (e.g., `/app/data_store`) and set `DATABASE_URL=sqlite:////app/data_store/moodflicks.db`.
- **Google Cloud Run / Render (stateless container)**:
  - Deploy using the **Docker** runtime and either attach a persistent disk or point `DATABASE_URL` to a managed PostgreSQL instance (e.g., Neon or Supabase — add `psycopg2-binary` to `requirements.txt` if using PostgreSQL).
- **Recommended Production Environment Variables**:
  - `TMDB_API_KEY`, `GROQ_API_KEY`, `SESSION_SECRET`
  - `COOKIE_SECURE=true` (when served over HTTPS)
  - Optional OAuth credentials: `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`, `YAHOO_CLIENT_ID` / `YAHOO_CLIENT_SECRET`, `APPLE_CLIENT_ID` / `APPLE_CLIENT_SECRET`.
