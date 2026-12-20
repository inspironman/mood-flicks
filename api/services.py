"""Movie discovery and AI recommendation services powered by TMDb and Groq AI."""

import asyncio
import logging
import os
import re
import time
from typing import Any, Optional
from urllib.parse import quote_plus

import httpx

logger = logging.getLogger(__name__)

# --- External API Constants ---
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

GENRE_MAP = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}


class TTLCache:
    """Bounded in-memory TTL cache with automatic expiry and oldest-entry eviction."""

    def __init__(self, ttl_seconds: int = 3600, max_size: int = 1024):
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._store: dict[Any, tuple[float, Any]] = {}

    def get(self, key: Any) -> Optional[Any]:
        entry = self._store.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: Any, value: Any) -> None:
        now = time.monotonic()
        if key not in self._store and len(self._store) >= self._max_size:
            expired = [k for k, (exp, _) in self._store.items() if now > exp]
            for k in expired:
                self._store.pop(k, None)
            if len(self._store) >= self._max_size:
                oldest_key = next(iter(self._store))
                self._store.pop(oldest_key, None)
        self._store[key] = (now + self._ttl, value)


class MovieService:
    """Handles TMDb catalog queries, fuzzy search, and Groq AI recommendations."""

    _STOP_WORDS = {
        "the", "on", "in", "at", "to", "for", "of", "a", "an",
        "and", "or", "with", "by", "from", "into", "about",
    }
    _FALLBACK_GROQ_MODELS = (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    )

    def __init__(self) -> None:
        self._details_cache = TTLCache(ttl_seconds=3600, max_size=1024)
        self._smart_search_cache = TTLCache(ttl_seconds=1800, max_size=512)
        self._timeout = httpx.Timeout(12.0)
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_client(self) -> httpx.AsyncClient:
        """Return a shared connection-pooled AsyncClient bound to the active event loop."""
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP connection pool on application shutdown."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    @property
    def tmdb_api_key(self) -> str:
        return os.getenv("TMDB_API_KEY", "")

    @property
    def groq_api_key(self) -> str:
        return os.getenv("GROQ_API_KEY", "")

    @property
    def groq_model(self) -> str:
        return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    @property
    def watch_region(self) -> str:
        return os.getenv("WATCH_REGION", "US").strip().upper() or "US"

    # --- TMDb Helpers ---

    async def _tmdb_get(self, client: httpx.AsyncClient, path: str, params: Optional[dict] = None) -> Optional[dict]:
        if not self.tmdb_api_key:
            raise RuntimeError("TMDB_API_KEY is not configured.")
        query = {"api_key": self.tmdb_api_key, "language": "en-US"}
        if params:
            query.update(params)
        try:
            resp = await client.get(f"{TMDB_BASE_URL}{path}", params=query, timeout=self._timeout)
            if resp.status_code == 200:
                return resp.json()
            logger.warning("TMDb %s returned status %s", path, resp.status_code)
        except httpx.HTTPError as exc:
            logger.warning("TMDb request %s failed: %s", path, exc)
        return None

    def _generate_tmdb_subqueries(self, query: str) -> list[str]:
        """Generate relaxed TMDb sub-queries to recover from swapped/misremembered words without LLM calls."""
        words = re.findall(r"[A-Za-z0-9']+", query.lower())
        if len(words) <= 1:
            return []

        content = [w for w in words if w not in self._STOP_WORDS and len(w) >= 2]
        has_the = "the" in words
        variants: list[str] = []
        full_clean = " ".join(words)

        def _add(candidate: str) -> None:
            c = candidate.strip()
            if len(c) >= 3 and c != full_clean and c not in variants:
                variants.append(c)

        if len(content) >= 2:
            if has_the:
                _add(f"{content[0]} the")
            _add(" ".join(content[:-1]))
        if len(content) >= 3:
            _add(" ".join(content[:2]))
        for w in content[:2]:
            if len(w) >= 3:
                _add(w)
        if len(content) >= 2 and len(content[-1]) >= 4:
            _add(content[-1])

        return variants[:4]

    def _filter_and_rank_search(
        self,
        raw_results: list[dict],
        query: str,
        limit: int,
        ai_ranks: Optional[dict[int, int]] = None,
    ) -> list[dict]:
        """Drop 0-vote junk stubs and rank real + fuzzy-matched movies by title relevance and popularity."""
        if not raw_results:
            return []

        q_lower = query.strip().lower()
        q_words = re.findall(r"[A-Za-z0-9']+", q_lower)
        q_token_set = set(q_words)
        q_content_set = {w for w in q_words if w not in self._STOP_WORDS}
        first_word = q_words[0] if q_words else ""
        ai_rank_map = ai_ranks or {}

        # Deduplicate by TMDb movie ID while preserving first seen entry
        deduped: list[dict] = []
        seen_ids: set[int] = set()
        for m in raw_results:
            mid = m.get("id")
            if mid and mid not in seen_ids:
                deduped.append(m)
                seen_ids.add(mid)

        # If we have plenty of real voted movies with posters, completely drop <15-vote stubs (e.g. 0.0/10 entries)
        strong_pool = [
            m for m in deduped if m.get("poster_path") and (m.get("vote_count") or 0) >= 15
        ]
        if len(strong_pool) >= min(6, limit):
            pool = strong_pool
        else:
            quality = [
                m
                for m in deduped
                if (m.get("poster_path") and ((m.get("vote_count") or 0) >= 5 or (m.get("overview") or "").strip()))
                or (m.get("vote_count") or 0) >= 10
            ]
            pool = quality if quality else deduped

        def _score(m: dict) -> float:
            mid = m.get("id", 0)
            title = (m.get("title") or "").strip().lower()
            t_words = re.findall(r"[A-Za-z0-9']+", title)
            t_token_set = set(t_words)

            has_poster = 1.0 if m.get("poster_path") else 0.0
            has_overview = 1.0 if (m.get("overview") or "").strip() else 0.0
            votes = float(m.get("vote_count") or 0)
            rating = float(m.get("vote_average") or 0.0)
            pop = float(m.get("popularity") or 0.0)

            exact_bonus = 50.0 if title == q_lower and votes >= 25 else (3.0 if title == q_lower else 0.0)
            substring_bonus = 22.0 if (title.startswith(q_lower) or q_lower in title) and votes >= 25 else 0.0

            # Token & structural overlap (e.g. "sex on the beach" -> "Sex and the City" shares "sex" + "the" + leading word)
            content_overlap = len(t_token_set & q_content_set) * 12.0 if votes >= 15 else 0.0
            all_overlap = len(t_token_set & q_token_set) * 6.0 if votes >= 15 else 0.0
            lead_bonus = 12.0 if (first_word and t_words and t_words[0] == first_word and votes >= 25) else 0.0

            ai_bonus = 0.0
            if mid in ai_rank_map and votes >= 10:
                rank_idx = ai_rank_map[mid]
                ai_bonus = max(45.0 - (rank_idx * 5.0), 10.0)

            vote_score = min(votes / 35.0, 35.0)
            rating_score = (rating * 1.2) if votes >= 50 else 0.0
            pop_score = min(pop, 18.0)
            return (
                (has_poster * 30.0)
                + (has_overview * 8.0)
                + exact_bonus
                + substring_bonus
                + content_overlap
                + all_overlap
                + lead_bonus
                + ai_bonus
                + vote_score
                + rating_score
                + pop_score
            )

        ranked = sorted(pool, key=_score, reverse=True)
        return ranked[:limit]

    def _has_confident_direct_match(self, raw_results: list[dict], query: str, min_strong: int = 4) -> bool:
        """Return True if literal TMDb search already found multiple strong, well-known title matches."""
        q_lower = query.strip().lower()
        strong = [
            m
            for m in raw_results
            if m.get("poster_path") and (m.get("vote_count") or 0) >= 50
        ]
        has_title_hit = any(
            q_lower in (m.get("title") or "").lower() or (m.get("title") or "").lower() in q_lower
            for m in strong
        )
        return has_title_hit and len(strong) >= min_strong

    async def _groq_resolve_search_titles(self, query: str, max_titles: int = 8) -> list[str]:
        """Use Groq AI to resolve typos, misremembered titles, or plot descriptions into real movie titles."""
        clean_q = query.strip()
        if len(clean_q) < 3 or not self.groq_api_key:
            return []

        cache_key = (clean_q.lower(), max_titles)
        cached = self._smart_search_cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = (
            f"A user searched for a movie using: '{clean_q}'. "
            "They may have made a typo, swapped or misremembered a word in the title "
            "(for example typing 'sex on the beach' when thinking of 'Sex and the City'), "
            "used a partial title, or described the movie's vibe/plot. "
            f"List {max_titles} real, famous movie titles they most likely mean or would find most relevant, best match first. "
            "Respond ONLY with exact official movie titles, one per line, no years."
        )
        try:
            titles = await self._groq_movie_titles(prompt, max_titles, temperature=0.3, max_tokens=450)
            if titles:
                self._smart_search_cache.set(cache_key, titles)
            return titles
        except Exception as exc:
            logger.warning("Smart search Groq fallback skipped for '%s': %s", clean_q, exc)
            return []

    async def _fetch_raw_by_title(self, client: httpx.AsyncClient, title: str) -> Optional[dict]:
        """Fetch the single best TMDb raw movie object for an AI-resolved title."""
        data = await self._tmdb_get(
            client,
            "/search/movie",
            {"query": title, "page": 1, "include_adult": "false"},
        )
        if not data:
            return None
        best = self._filter_and_rank_search(data.get("results", []), title, 1)
        return best[0] if best else None

    async def _smart_raw_search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int,
        use_ai: bool = False,
    ) -> tuple[list[dict], set[int]]:
        """Combine literal TMDb search, relaxed TMDb sub-queries, and optional Groq AI fuzzy resolution."""
        clean_q = query.strip()
        direct_task = self._tmdb_get(
            client,
            "/search/movie",
            {"query": clean_q, "page": 1, "include_adult": "false"},
        )

        if use_ai:
            data, ai_titles = await asyncio.gather(
                direct_task,
                self._groq_resolve_search_titles(clean_q, max_titles=8),
            )
        else:
            data = await direct_task
            ai_titles = []

        direct_raw = data.get("results", []) if data else []
        direct_ids = {m["id"] for m in direct_raw if m.get("id")}
        combined = list(direct_raw)
        smart_added_ids: set[int] = set()
        ai_ranks: dict[int, int] = {}

        # Always run relaxed TMDb sub-queries when literal matches are weak/few (fast, 0 LLM quota!)
        if not self._has_confident_direct_match(direct_raw, clean_q, min_strong=5):
            subqueries = self._generate_tmdb_subqueries(clean_q)
            if subqueries:
                sub_responses = await asyncio.gather(
                    *(
                        self._tmdb_get(
                            client,
                            "/search/movie",
                            {"query": sq, "page": 1, "include_adult": "false"},
                        )
                        for sq in subqueries
                    )
                )
                for resp in sub_responses:
                    if not resp:
                        continue
                    for m in resp.get("results", [])[:8]:
                        mid = m.get("id")
                        if mid and mid not in direct_ids and (m.get("vote_count") or 0) >= 25 and m.get("poster_path"):
                            combined.append(m)
                            smart_added_ids.add(mid)

        # Merge AI-resolved movie titles when use_ai=True (submitted searches & plot queries)
        if ai_titles:
            resolved_raw = await asyncio.gather(*(self._fetch_raw_by_title(client, t) for t in ai_titles))
            for idx, item in enumerate(resolved_raw):
                if not item or not item.get("id"):
                    continue
                mid = item["id"]
                if mid not in ai_ranks:
                    ai_ranks[mid] = idx
                if mid not in direct_ids:
                    combined.append(item)
                    smart_added_ids.add(mid)

        ranked = self._filter_and_rank_search(combined, clean_q, limit, ai_ranks=ai_ranks)
        return ranked, smart_added_ids

    async def search_movies(self, query: str, limit: int = 8) -> list[dict]:
        """Fast keystroke autocomplete using TMDb + sub-query relaxation (preserves Groq rate limits)."""
        if not query.strip():
            return []
        client = self._get_client()
        ranked, smart_ids = await self._smart_raw_search(client, query, limit, use_ai=False)
        return [
            {
                "id": m["id"],
                "title": m["title"],
                "release_date": m.get("release_date") or "",
                "vote_average": round(float(m.get("vote_average") or 0), 1),
                "poster_path": f"{TMDB_IMAGE_BASE}{m['poster_path']}" if m.get("poster_path") else None,
                "smart_match": m["id"] in smart_ids,
            }
            for m in ranked
        ]

    def _extract_watch_providers(self, raw_providers: dict) -> tuple[list[str], Optional[str]]:
        """Extract up to 3 top streaming/rental providers for the configured region."""
        results = raw_providers.get("results", {}) if isinstance(raw_providers, dict) else {}
        if not results:
            return [], None

        region_data = results.get(self.watch_region) or results.get("US") or results.get("GB")
        if not region_data:
            region_data = next(iter(results.values()), {})

        watch_link = region_data.get("link")
        names: list[str] = []
        seen: set[str] = set()

        for key in ("flatrate", "free", "ads"):
            for p in region_data.get(key, []):
                name = (p.get("provider_name") or "").strip()
                if name and name not in seen:
                    names.append(name)
                    seen.add(name)
                if len(names) >= 3:
                    return names, watch_link

        if not names:
            for p in region_data.get("rent", [])[:2]:
                name = (p.get("provider_name") or "").strip()
                if name and name not in seen:
                    names.append(f"{name} (Rent)")
                    seen.add(name)

        return names, watch_link

    def _parse_extended_details(self, data: Optional[dict]) -> dict:
        """Extract genres, runtime, director, YouTube trailer, and streaming providers from a TMDb detail payload."""
        details: dict[str, Any] = {
            "genre": [],
            "runtime": None,
            "director": "Unknown",
            "trailer_link": None,
            "providers": [],
            "watch_link": None,
        }
        if not data:
            return details

        details["genre"] = [g["name"] for g in data.get("genres", [])]
        details["runtime"] = data.get("runtime")
        crew = data.get("credits", {}).get("crew", [])
        details["director"] = next((c["name"] for c in crew if c.get("job") == "Director"), "Unknown")

        videos = [
            v for v in data.get("videos", {}).get("results", []) if v.get("site") == "YouTube" and v.get("key")
        ]
        trailer = (
            next((v for v in videos if v.get("type") == "Trailer" and v.get("official")), None)
            or next((v for v in videos if v.get("type") == "Trailer"), None)
            or next((v for v in videos if v.get("type") in ("Teaser", "Clip")), None)
        )
        if trailer:
            details["trailer_link"] = f"https://www.youtube.com/watch?v={trailer['key']}"

        providers, watch_link = self._extract_watch_providers(data.get("watch/providers", {}))
        details["providers"] = providers
        details["watch_link"] = watch_link
        return details

    async def _get_extended_details(self, client: httpx.AsyncClient, movie_id: int) -> dict:
        cached = self._details_cache.get(movie_id)
        if cached is not None:
            return cached

        data = await self._tmdb_get(
            client,
            f"/movie/{movie_id}",
            {
                "append_to_response": "credits,videos,watch/providers",
                "include_video_language": "en,null",
            },
        )
        details = self._parse_extended_details(data)
        self._details_cache.set(movie_id, details)
        return details

    async def _enrich_movie(self, client: httpx.AsyncClient, raw_movie: dict) -> dict:
        movie_id = raw_movie["id"]
        ext = await self._get_extended_details(client, movie_id)
        genres = ext["genre"] or [
            GENRE_MAP[gid] for gid in raw_movie.get("genre_ids", []) if gid in GENRE_MAP
        ]
        title = raw_movie.get("title", "Untitled")
        release_date = raw_movie.get("release_date") or ""
        year = release_date[:4]
        yt_query = quote_plus(f"{title} {year} official trailer".strip())
        return {
            "id": movie_id,
            "title": title,
            "overview": raw_movie.get("overview") or "No overview available.",
            "release_date": release_date,
            "vote_average": round(float(raw_movie.get("vote_average") or 0), 1),
            "poster_path": f"{TMDB_IMAGE_BASE}{raw_movie['poster_path']}" if raw_movie.get("poster_path") else None,
            "genre": genres,
            "runtime": ext["runtime"],
            "director": ext["director"],
            "trailer_link": ext["trailer_link"],
            "trailer_search_link": f"https://www.youtube.com/results?search_query={yt_query}",
            "providers": ext.get("providers", []),
            "watch_link": ext.get("watch_link"),
        }

    # --- Public Recommendation Methods ---

    async def get_movie_by_id(self, movie_id: int) -> Optional[dict]:
        """Fetch and enrich a single exact movie by TMDb ID (used when selected from autocomplete)."""
        client = self._get_client()
        data = await self._tmdb_get(
            client,
            f"/movie/{movie_id}",
            {
                "append_to_response": "credits,videos,watch/providers",
                "include_video_language": "en,null",
            },
        )
        if not data or not data.get("id"):
            return None

        self._details_cache.set(movie_id, self._parse_extended_details(data))
        return await self._enrich_movie(client, data)

    async def search_enriched_movies(self, query: str, limit: int = 10) -> list[dict]:
        """Return exact TMDb match if one exists; otherwise ask Groq for the 8-10 closest matches."""
        clean_q = query.strip()
        if not clean_q:
            return []

        q_lower = clean_q.lower()
        client = self._get_client()
        direct_data = await self._tmdb_get(
            client,
            "/search/movie",
            {"query": clean_q, "page": 1, "include_adult": "false"},
        )
        direct_raw = direct_data.get("results", []) if direct_data else []

        # 1. If a real, voted exact title match exists on TMDb, return ONLY the exact match(es)
        exact_matches = [
            m
            for m in direct_raw
            if (m.get("title") or "").strip().lower() == q_lower
            and m.get("poster_path")
            and (m.get("vote_count") or 0) >= 20
        ]
        if exact_matches:
            exact_ranked = self._filter_and_rank_search(exact_matches, clean_q, limit=4)
            enriched_exact = list(await asyncio.gather(*(self._enrich_movie(client, m) for m in exact_ranked)))
            for item in enriched_exact:
                item["smart_match"] = False
            return enriched_exact

        # 2. Otherwise go to Groq AI for the 8-10 closest matches
        target_count = max(8, min(limit, 10))
        ai_titles = await self._groq_resolve_search_titles(clean_q, max_titles=10)
        candidates: list[dict] = []
        ai_ranks: dict[int, int] = {}
        smart_ids: set[int] = set()
        direct_ids = {m["id"] for m in direct_raw if m.get("id")}

        if ai_titles:
            resolved_raw = await asyncio.gather(*(self._fetch_raw_by_title(client, t) for t in ai_titles))
            for idx, item in enumerate(resolved_raw):
                if item and item.get("id") and item.get("poster_path"):
                    mid = item["id"]
                    if mid not in ai_ranks:
                        ai_ranks[mid] = idx
                        candidates.append(item)
                        if mid not in direct_ids:
                            smart_ids.add(mid)

        # Include strong direct TMDb hits (e.g. popular foreign/alternative title matches with >= 80 votes)
        seen_cand_ids = {m["id"] for m in candidates}
        for m in direct_raw:
            mid = m.get("id")
            if mid and mid not in seen_cand_ids and m.get("poster_path") and (m.get("vote_count") or 0) >= 80:
                candidates.append(m)
                seen_cand_ids.add(mid)

        # Emergency fallback to TMDb sub-queries only if Groq returned nothing (e.g. offline/no key)
        if not candidates:
            ranked_fallback, smart_ids = await self._smart_raw_search(client, clean_q, target_count, use_ai=False)
            candidates = ranked_fallback

        ranked = self._filter_and_rank_search(candidates, clean_q, limit=target_count, ai_ranks=ai_ranks)
        if not ranked:
            return []
        enriched = list(await asyncio.gather(*(self._enrich_movie(client, m) for m in ranked)))
        for item in enriched:
            item["smart_match"] = item["id"] in smart_ids
        return enriched

    async def get_movie_list(self, category: str, page: int = 1) -> list[dict]:
        """Fetch top_rated, trending, or upcoming movies from TMDb."""
        endpoints = {
            "top_rated": "/movie/top_rated",
            "trending": "/trending/movie/day",
            "upcoming": "/movie/upcoming",
        }
        path = endpoints.get(category)
        if not path:
            raise ValueError(f"Unsupported category: {category}")

        client = self._get_client()
        data = await self._tmdb_get(client, path, {"page": page})
        if not data:
            return []
        return list(await asyncio.gather(*(self._enrich_movie(client, m) for m in data.get("results", []))))

    async def get_similar_recommendations(
        self,
        movie_title: str,
        limit: int = 8,
        excluded_ids: Optional[set[int]] = None,
        seed_movie_id: Optional[int] = None,
    ) -> tuple[Optional[str], list[dict]]:
        """Recommend unwatched movies similar to an exact selected movie or Groq-resolved closest title."""
        excluded = excluded_ids or set()
        clean_q = movie_title.strip()
        client = self._get_client()
        seed: Optional[dict] = None

        # 1. Exact movie selected from autocomplete dropdown
        if seed_movie_id:
            exact_data = await self._tmdb_get(client, f"/movie/{seed_movie_id}")
            if exact_data and exact_data.get("id"):
                seed = exact_data

        # 2. Exact popular title typed manually
        if not seed and clean_q:
            direct_data = await self._tmdb_get(
                client,
                "/search/movie",
                {"query": clean_q, "page": 1, "include_adult": "false"},
            )
            direct_raw = direct_data.get("results", []) if direct_data else []
            exact_hits = [
                m
                for m in direct_raw
                if (m.get("title") or "").strip().lower() == clean_q.lower()
                and (m.get("vote_count") or 0) >= 20
            ]
            if exact_hits:
                seed = self._filter_and_rank_search(exact_hits, clean_q, limit=1)[0]
            else:
                # 3. Otherwise ask Groq for the closest matching movie title
                ai_titles = await self._groq_resolve_search_titles(clean_q, max_titles=3)
                for t in ai_titles:
                    resolved = await self._fetch_raw_by_title(client, t)
                    if resolved:
                        seed = resolved
                        break
                if not seed and direct_raw:
                    fallback = self._filter_and_rank_search(direct_raw, clean_q, limit=1)
                    seed = fallback[0] if fallback else None

        if not seed:
            return None, []
        seed_id, seed_title = seed["id"], seed["title"]
        seen_ids = set(excluded) | {seed_id}
        recs: list[dict] = []

        def _append_unseen(items: list[dict]) -> None:
            for m in items:
                if m["id"] not in seen_ids and m.get("poster_path"):
                    recs.append(m)
                    seen_ids.add(m["id"])

        rec_data = await self._tmdb_get(client, f"/movie/{seed_id}/recommendations", {"page": 1})
        if rec_data:
            _append_unseen(rec_data.get("results", []))

        if len(recs) < limit:
            sim_data = await self._tmdb_get(client, f"/movie/{seed_id}/similar", {"page": 1})
            if sim_data:
                _append_unseen(sim_data.get("results", []))

        if len(recs) < limit:
            rec_page2 = await self._tmdb_get(client, f"/movie/{seed_id}/recommendations", {"page": 2})
            if rec_page2:
                _append_unseen(rec_page2.get("results", []))

        enriched = list(await asyncio.gather(*(self._enrich_movie(client, m) for m in recs[:limit])))
        return seed_title, enriched

    # --- Groq AI Recommendations ---

    async def _groq_movie_titles(
        self,
        prompt: str,
        count: int,
        temperature: float = 0.75,
        max_tokens: int = 700,
    ) -> list[str]:
        """Query Groq's chat completions API with automatic multi-model failover on 429/empty responses."""
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        models_to_try = list(dict.fromkeys([self.groq_model, *self._FALLBACK_GROQ_MODELS]))
        last_status: Optional[int] = None

        client = self._get_client()
        for model_name in models_to_try:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a movie recommendation expert. "
                            "Respond ONLY with movie titles, one per line, without numbering, commentary, or years."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if "gpt-oss" in model_name:
                payload["reasoning_effort"] = "low"

            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {self.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except httpx.HTTPError as exc:
                logger.warning("Groq HTTP error on %s: %s", model_name, exc)
                continue

            last_status = resp.status_code

            if resp.status_code == 429 or resp.status_code >= 500:
                logger.warning("Groq model %s returned %s; failing over to next model.", model_name, resp.status_code)
                continue

            if resp.status_code != 200:
                logger.error("Groq API error %s on %s: %s", resp.status_code, model_name, resp.text)
                continue

            content = resp.json().get("choices", [{}])[0].get("message", {}).get("content") or ""
            titles: list[str] = []
            seen_lower: set[str] = set()
            for line in content.strip().splitlines():
                cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip().strip("-•*\"' ")
                cleaned = re.sub(r"\s*\((?:19|20)\d{2}\)\s*$", "", cleaned).strip()
                if cleaned and cleaned.lower() not in seen_lower:
                    titles.append(cleaned)
                    seen_lower.add(cleaned.lower())

            if titles:
                return titles[:count]
            logger.warning("Groq model %s returned empty titles; trying fallback model.", model_name)

        raise RuntimeError(f"Groq AI request failed (status {last_status or 'empty'}).")

    async def _enrich_by_title(self, client: httpx.AsyncClient, title: str) -> Optional[dict]:
        data = await self._tmdb_get(
            client,
            "/search/movie",
            {"query": title, "page": 1, "include_adult": "false"},
        )
        results = self._filter_and_rank_search(data.get("results", []), title, 1) if data else []
        if not results:
            return None
        return await self._enrich_movie(client, results[0])

    async def _resolve_unwatched_titles(
        self,
        titles: list[str],
        count: int,
        excluded_ids: set[int],
        excluded_titles: list[str],
    ) -> list[dict]:
        """Enrich Groq titles via TMDb while strictly excluding already-watched/disliked movies."""
        excluded_lower = {t.strip().lower() for t in excluded_titles}
        filtered_titles = [t for t in titles if t.strip().lower() not in excluded_lower]

        client = self._get_client()
        enriched = await asyncio.gather(*(self._enrich_by_title(client, t) for t in filtered_titles))

        seen_ids = set(excluded_ids)
        movies: list[dict] = []
        for m in enriched:
            if m is not None and m["id"] not in seen_ids and m["title"].strip().lower() not in excluded_lower:
                movies.append(m)
                seen_ids.add(m["id"])
            if len(movies) >= count:
                break
        return movies

    async def get_ai_recommendations(
        self,
        mode: str,
        query: str,
        count: int = 8,
        language: str = "Any",
        era: str = "Any",
        taste_profile: Optional[dict] = None,
    ) -> list[dict]:
        """Generate free, focused genre/mood picks with Groq AI — excluding watched films without over-constraining the search."""
        count = max(1, min(count, 20))
        profile = taste_profile or {}
        excluded_ids: set[int] = profile.get("excluded_ids", set())
        excluded_titles: list[str] = profile.get("excluded_titles", [])

        lang_clause = (
            f" All recommended films MUST be originally in {language} language."
            if language and language != "Any"
            else " Mix international and English-language cinema where appropriate."
        )
        era_map = {
            "recent": " Focus on standout films released from 2020 to present.",
            "hidden_gems": " Prioritize underrated hidden gems and cult favorites over obvious mainstream blockbusters.",
            "classics": " Focus on acclaimed modern classics from 1995 to 2019.",
        }
        era_clause = era_map.get(era, " Include a fresh mix of acclaimed hits and lesser-known gems.")

        exclude_clause = (
            f" NEVER include any of these already-watched movies: {', '.join(excluded_titles[:40])}."
            if excluded_titles
            else ""
        )

        # Ask for a few extra candidates when exclusions exist so we still return `count` fresh picks
        request_count = min(count + (4 if excluded_ids else 0), 24)

        if mode == "genre":
            prompt = (
                f"Curate {request_count} unforgettable {query.strip()} movies that genuinely stand out for storytelling, "
                f"craft, and rewatchability.{lang_clause}{era_clause}{exclude_clause} "
                "Avoid generic cliché lists. Output ONLY the exact movie titles, one per line."
            )
        elif mode == "mood":
            prompt = (
                f"Curate {request_count} movies specifically tailored for someone feeling '{query.strip()}'. "
                f"Match the emotional tone, pacing, and atmosphere to that exact mood.{lang_clause}{era_clause}{exclude_clause} "
                "Avoid generic cliché lists. Output ONLY the exact movie titles, one per line."
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        titles = await self._groq_movie_titles(prompt, request_count)
        if not titles:
            raise RuntimeError("AI did not return any movie titles. Please try again.")

        movies = await self._resolve_unwatched_titles(titles, count, excluded_ids, excluded_titles)
        if not movies:
            raise RuntimeError("Could not find fresh unwatched matches on TMDb. Please try another prompt.")
        return movies

    async def get_for_you_recommendations(self, activity_profile: dict, count: int = 12) -> list[dict]:
        """Curate a deeply personalized For You feed from likes, dislikes, wishlist, and recent searches."""
        excluded_ids: set[int] = activity_profile.get("excluded_ids", set())
        excluded_titles: list[str] = activity_profile.get("excluded_titles", [])
        liked_titles: list[str] = activity_profile.get("liked_titles", [])
        disliked_titles: list[str] = activity_profile.get("disliked_titles", [])
        wishlist_titles: list[str] = activity_profile.get("wishlist_titles", [])
        recent_searches: list[str] = activity_profile.get("recent_searches", [])
        preferred_languages: list[str] = activity_profile.get("preferred_languages", [])

        signals = []
        if liked_titles:
            signals.append(f"- Movies the user LOVED: {', '.join(liked_titles[:15])}")
        if wishlist_titles:
            signals.append(f"- Movies on their Wishlist (interested in): {', '.join(wishlist_titles[:10])}")
        if recent_searches:
            signals.append(f"- Their recent searches & moods: {', '.join(recent_searches[:10])}")
        if preferred_languages:
            signals.append(f"- Languages they recently explored: {', '.join(preferred_languages[:4])}")
        if disliked_titles:
            signals.append(f"- Movies they DISLIKED (avoid similar vibe/tone): {', '.join(disliked_titles[:15])}")

        exclude_clause = (
            f"STRICT RULE: NEVER recommend any of these already-watched/disliked movies: {', '.join(excluded_titles[:50])}."
            if excluded_titles
            else ""
        )

        request_count = min(count + 5, 24)
        if signals:
            prompt = (
                f"Curate {request_count} fresh, surprising, high-quality movies personalized for this viewer based on their activity:\n"
                + "\n".join(signals)
                + f"\n{exclude_clause}\n"
                "Balance their proven taste with exciting new discoveries. Output ONLY the exact movie titles, one per line."
            )
        else:
            prompt = (
                f"Curate {request_count} diverse, critically acclaimed, modern standout movies across genres "
                f"(thriller, sci-fi, drama, comedy, international cinema) to help a new viewer discover their taste. "
                f"{exclude_clause} Output ONLY the exact movie titles, one per line."
            )

        titles = await self._groq_movie_titles(prompt, request_count, temperature=0.85)
        if not titles:
            raise RuntimeError("AI did not return any For You picks. Please try again.")

        movies = await self._resolve_unwatched_titles(titles, count, excluded_ids, excluded_titles)
        if not movies:
            raise RuntimeError("Could not find fresh unwatched For You picks right now. Please try refreshing.")
        return movies

    async def get_surprise_recommendations(
        self,
        vibe: str,
        activity_profile: Optional[dict] = None,
        count: int = 4,
    ) -> list[dict]:
        """Curate an instant batch of high-variety, unwatched surprise movies matched to the moment."""
        profile = activity_profile or {}
        excluded_ids: set[int] = profile.get("excluded_ids", set())
        excluded_titles: list[str] = profile.get("excluded_titles", [])
        disliked_titles: list[str] = profile.get("disliked_titles", [])

        exclude_clause = (
            f" NEVER include any of these already-watched movies: {', '.join(excluded_titles[:45])}."
            if excluded_titles
            else ""
        )
        avoid_clause = (
            f" Avoid movies with a similar vibe to: {', '.join(disliked_titles[:10])}."
            if disliked_titles
            else ""
        )

        request_count = min(count + 4, 16)
        clean_vibe = (vibe or "evening crowd-pleaser").strip()[:80]
        prompt = (
            f"Surprise the viewer with {request_count} gripping, high-rated, wildly entertaining movies "
            f"perfect for a '{clean_vibe}' moment. Mix clever crowd-pleasers with at least two unexpected hidden gems "
            f"across different genres or countries.{avoid_clause}{exclude_clause} "
            "Output ONLY the exact movie titles, one per line."
        )

        titles = await self._groq_movie_titles(prompt, request_count, temperature=0.92)
        if not titles:
            raise RuntimeError("AI could not roll surprise picks right now. Please try again.")

        movies = await self._resolve_unwatched_titles(titles, count, excluded_ids, excluded_titles)
        if not movies:
            raise RuntimeError("Could not match surprise picks on TMDb. Roll again!")
        return movies


# Singleton service instance used across routes
movie_service = MovieService()
