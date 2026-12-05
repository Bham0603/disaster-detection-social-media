from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost, parse_created_at

logger = logging.getLogger(__name__)


class XProvider(LiveProvider):
    """Official X (Twitter) API v2 recent search provider (requires X_BEARER_TOKEN)."""

    provider_name = "x_api"
    is_official = False
    attribution = "X (Twitter) API v2"
    requires_credentials = True
    supports_query_search = True

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://api.twitter.com/2/tweets/search/recent"
        self.bearer_token = os.environ.get("X_BEARER_TOKEN", "").strip()

    def _get_headers(self) -> Dict[str, str]:
        if not self.bearer_token:
            raise ValueError("X_BEARER_TOKEN environment variable is not set.")
        return {"Authorization": f"Bearer {self.bearer_token}"}

    def fetch_posts(self, query: str, limit: int = 10) -> List[NormalizedPost]:
        self.last_error = None
        if not self.bearer_token:
            self.last_error = "Missing X_BEARER_TOKEN"
            self.last_status = "UNCONFIGURED"
            return []

        params = {
            "query": query,
            "max_results": max(10, min(int(limit), 100)),  # X API requires 10-100
            "tweet.fields": "created_at,lang,author_id,referenced_tweets",
            "expansions": "attachments.media_keys",
            "media.fields": "url,preview_image_url",
        }

        try:
            response = request_with_retry(
                requests.get,
                self.base_url,
                max_retries=self.max_retries,
                timeout=self.timeout,
                headers=self._get_headers(),
                params=params,
            )
            data = response.json()

            tweets = data.get("data", []) or []
            includes = data.get("includes", {}) or {}
            media = {m["media_key"]: m for m in includes.get("media", []) if "media_key" in m}

            self.last_status = "OK"
            return [self._normalize_post(t, media) for t in tweets]
        except Exception as e:
            self.last_error = f"X API error for '{query}': {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def _normalize_post(self, raw: dict, media_map: dict) -> NormalizedPost:
        post_id = raw.get("id", "")
        author = raw.get("author_id", "unknown")
        text = raw.get("text", "")

        created_at_str = raw.get("created_at")
        try:
            created_at = parse_created_at(created_at_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        media_urls: List[str] = []
        attachments = raw.get("attachments", {})
        if "media_keys" in attachments:
            for mk in attachments["media_keys"]:
                m = media_map.get(mk, {})
                if "url" in m:
                    media_urls.append(m["url"])
                elif "preview_image_url" in m:
                    media_urls.append(m["preview_image_url"])

        post_url = f"https://twitter.com/i/web/status/{post_id}" if post_id else None

        is_repost = any(
            ref.get("type") == "retweeted" for ref in raw.get("referenced_tweets", [])
        )

        return NormalizedPost(
            post_id=post_id,
            external_post_id=post_id,
            source="x_api",
            author_id_or_handle=author,
            text=text,
            created_at=created_at,
            collected_at=datetime.now(timezone.utc),
            language=raw.get("lang", "en"),
            post_url=post_url,
            media_urls=media_urls,
            is_repost=is_repost,
            is_official_source=False,
            verification_status="unverified_social",
            raw_payload_reference=raw,
        )

    def health_check(self) -> Tuple[bool, str]:
        if not self.bearer_token:
            self.last_status = "UNCONFIGURED"
            return False, "Missing X_BEARER_TOKEN"
        try:
            request_with_retry(
                requests.get,
                self.base_url,
                max_retries=1,
                timeout=min(self.timeout, 8.0),
                headers=self._get_headers(),
                params={"query": "earthquake", "max_results": 10},
            )
            self.last_status = "OK"
            return True, "X API v2 is healthy"
        except Exception as e:
            self.last_status = "ERROR"
            return False, f"X API health check failed: {e}"
