from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from src.live.schema import NormalizedPost

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "AI-Disaster-Monitor/2.0 (Global Situational Awareness)"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def request_with_retry(
    request_fn: Callable[..., requests.Response],
    url: str,
    *,
    max_retries: int = 2,
    backoff_seconds: float = 1.0,
    timeout: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> requests.Response:
    """Execute an HTTP request with bounded retries and Retry-After handling."""
    merged_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        merged_headers.update(headers)

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = request_fn(
                url,
                headers=merged_headers,
                timeout=timeout,
                **kwargs,
            )
            status = getattr(response, "status_code", 200)
            if status in RETRYABLE_STATUS_CODES and attempt < max_retries:
                retry_after = None
                resp_headers = getattr(response, "headers", None)
                if isinstance(resp_headers, dict):
                    retry_after = resp_headers.get("Retry-After")
                delay = backoff_seconds * (2**attempt)
                if retry_after:
                    try:
                        delay = min(30.0, float(retry_after))
                    except (TypeError, ValueError):
                        pass
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_seconds * (2**attempt))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            raise

    assert last_exc is not None
    raise last_exc


class LiveProvider(ABC):
    """Base adapter interface for all social-media and official disaster providers."""

    provider_name: str = "base"
    is_official: bool = False
    attribution: str = ""
    requires_credentials: bool = False
    supports_query_search: bool = True

    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.timeout = float(self.config.get("polling", {}).get("timeout_seconds", 10))
        self.max_retries = int(self.config.get("polling", {}).get("max_retries", 2))
        self.last_error: Optional[str] = None
        self.last_status: str = "UNKNOWN"

    @abstractmethod
    def fetch_posts(self, query: str = "", limit: int = 20) -> List[NormalizedPost]:
        """Fetch records for a query (or feed) and return NormalizedPost items."""

    def fetch_for_cycle(
        self, queries: Optional[List[str]] = None, limit: int = 20
    ) -> Tuple[List[NormalizedPost], List[str]]:
        """Fetch records for a polling cycle, returning (posts, errors)."""
        self.last_error = None
        if not self.supports_query_search:
            posts = self.fetch_posts("", limit=limit)
            errors = [self.last_error] if self.last_error else []
            return posts, errors

        all_posts: List[NormalizedPost] = []
        errors: List[str] = []
        for q in queries or []:
            batch = self.fetch_posts(q, limit=limit)
            if self.last_error:
                errors.append(f"{q}: {self.last_error}")
                self.last_error = None
            all_posts.extend(batch)
        return all_posts, errors

    @abstractmethod
    def health_check(self) -> Tuple[bool, str]:
        """Return (is_healthy, human_readable_message)."""
