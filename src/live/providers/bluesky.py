from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost, parse_created_at

logger = logging.getLogger(__name__)


class BlueskyProvider(LiveProvider):
    """Bluesky AT Protocol search provider.

    Uses `https://api.bsky.app/xrpc/app.bsky.feed.searchPosts` for public
    unauthenticated single-page search (Bluesky restricts cursor pagination on
    unauthenticated endpoints and blocks `public.api.bsky.app` search with 403).
    When `BLUESKY_USERNAME` and `BLUESKY_PASSWORD` (App Password) are set,
    creates a session via `bsky.social` to enable authenticated paginated search.
    """

    provider_name = "bluesky"
    is_official = False
    attribution = "Bluesky Social (AT Protocol)"
    requires_credentials = False
    supports_query_search = True

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        provider_cfg = self.config.get("providers", {}).get("bluesky", {})
        self.public_search_url = provider_cfg.get(
            "public_search_url",
            "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts",
        )
        self.pds_host = provider_cfg.get("pds_host", "https://bsky.social").rstrip("/")
        # Keep `base_url` attribute for backward compatibility with callers/tests
        self.base_url = self.public_search_url
        self.username = os.environ.get("BLUESKY_USERNAME", "").strip()
        self.password = os.environ.get("BLUESKY_PASSWORD", "").strip()
        self._access_jwt: Optional[str] = None
        self.max_pages = int(provider_cfg.get("max_pages", 2))
        self.language = self.config.get("filters", {}).get("language")

    def _authenticate(self) -> Optional[str]:
        if not (self.username and self.password):
            return None
        session_url = f"{self.pds_host}/xrpc/com.atproto.server.createSession"
        resp = request_with_retry(
            requests.post,
            session_url,
            max_retries=1,
            timeout=self.timeout,
            json={"identifier": self.username, "password": self.password},
        )
        data = resp.json()
        self._access_jwt = data.get("accessJwt")
        return self._access_jwt

    def _search_page(
        self,
        query: str,
        limit: int,
        cursor: Optional[str] = None,
        use_auth: bool = False,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "q": query,
            "limit": max(1, min(int(limit), 100)),
            "sort": "latest",
        }
        headers: Dict[str, str] = {}
        url = self.public_search_url

        if self.language:
            params["lang"] = self.language

        if use_auth:
            if not self._access_jwt:
                self._authenticate()
            if self._access_jwt:
                url = f"{self.pds_host}/xrpc/app.bsky.feed.searchPosts"
                headers["Authorization"] = f"Bearer {self._access_jwt}"
                if cursor:
                    params["cursor"] = cursor

        response = request_with_retry(
            requests.get,
            url,
            max_retries=self.max_retries,
            timeout=self.timeout,
            params=params,
            headers=headers,
        )
        return response.json()

    def fetch_posts(self, query: str, limit: int = 20) -> List[NormalizedPost]:
        self.last_error = None
        if not query or not query.strip():
            return []

        has_creds = bool(self.username and self.password)
        collected: List[NormalizedPost] = []
        cursor: Optional[str] = None
        pages = self.max_pages if has_creds else 1
        remaining = max(1, int(limit))

        try:
            for page_idx in range(pages):
                if remaining <= 0:
                    break
                page_limit = min(remaining, 100)
                try:
                    data = self._search_page(
                        query, limit=page_limit, cursor=cursor, use_auth=has_creds
                    )
                except requests.HTTPError as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    # If auth token expired, clear token and try once more; if creds fail,
                    # fall back to public endpoint ONLY on page 0 without cursor.
                    if has_creds and status == 401 and page_idx == 0:
                        self._access_jwt = None
                        data = self._search_page(
                            query, limit=page_limit, cursor=cursor, use_auth=True
                        )
                    else:
                        raise

                posts = data.get("posts", []) or []
                for p in posts:
                    if p:
                        collected.append(self._normalize_post(p))
                        remaining -= 1
                        if remaining <= 0:
                            break

                cursor = data.get("cursor")
                if not cursor or not posts or not has_creds:
                    break

            self.last_status = "OK"
            return collected
        except Exception as e:
            self.last_error = f"Bluesky fetch error for '{query}': {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def _normalize_post(self, raw: dict) -> NormalizedPost:
        post_id = raw.get("uri", "")
        author_obj = raw.get("author") or {}
        author = author_obj.get("handle") or author_obj.get("did") or "unknown"
        record = raw.get("record") or {}
        text = record.get("text", "") or ""

        created_at_str = record.get("createdAt")
        try:
            created_at = parse_created_at(created_at_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        langs = record.get("langs")
        lang = langs[0] if isinstance(langs, list) and langs else None

        media_urls: List[str] = []
        embed = raw.get("embed") or {}
        embed_type = embed.get("$type", "")
        if embed_type == "app.bsky.embed.images#view":
            for img in embed.get("images", []):
                if img.get("thumb"):
                    media_urls.append(img["thumb"])
                elif img.get("fullsize"):
                    media_urls.append(img["fullsize"])
        elif embed_type == "app.bsky.embed.recordWithMedia#view":
            media = embed.get("media") or {}
            for img in media.get("images", []):
                if img.get("thumb"):
                    media_urls.append(img["thumb"])

        post_url = None
        if post_id and author:
            parts = post_id.split("/")
            if len(parts) >= 3:
                rkey = parts[-1]
                post_url = f"https://bsky.app/profile/{author}/post/{rkey}"

        is_repost = bool(
            embed_type in {"app.bsky.embed.record#view", "app.bsky.embed.recordWithMedia#view"}
            and not text.strip()
        )

        return NormalizedPost(
            post_id=post_id,
            external_post_id=post_id,
            source="bluesky",
            author_id_or_handle=author,
            text=text,
            created_at=created_at,
            collected_at=datetime.now(timezone.utc),
            language=lang,
            post_url=post_url,
            media_urls=media_urls,
            is_repost=is_repost,
            is_official_source=False,
            verification_status="unverified_social",
            raw_payload_reference=raw,
        )

    def health_check(self) -> Tuple[bool, str]:
        try:
            if self.username and self.password:
                self._authenticate()
                self._search_page("disaster", limit=1, use_auth=True)
                self.last_status = "OK"
                self.last_error = None
                return True, "Bluesky API is healthy (authenticated session)"

            response = request_with_retry(
                requests.get,
                self.public_search_url,
                max_retries=1,
                timeout=min(self.timeout, 8.0),
                params={"q": "disaster", "limit": 1},
            )
            if response.status_code == 200:
                self.last_status = "OK"
                self.last_error = None
                return True, "Bluesky Public Search API is healthy (single-page public mode)"
            return False, f"Bluesky API returned unexpected status {response.status_code}"
        except Exception as e:
            self.last_status = "ERROR"
            self.last_error = str(e)
            return False, f"Bluesky API connection failed: {e}"
