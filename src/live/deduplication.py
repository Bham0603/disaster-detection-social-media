from __future__ import annotations

import hashlib
import re


class Deduplicator:
    """Checks both in-memory cache and persistent SQLite records for duplicate posts."""

    def __init__(self, db):
        self.db = db
        self._text_hash_cache: set[str] = set()

    @staticmethod
    def _normalize_for_hash(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"[^a-z0-9]", "", text)
        return text

    @classmethod
    def compute_hash(cls, text: str) -> str:
        norm = cls._normalize_for_hash(text)
        if not norm:
            return ""
        return hashlib.md5(norm.encode("utf-8")).hexdigest()

    def is_duplicate(
        self, post_id: str, text: str, allow_official_update: bool = False
    ) -> bool:
        """Return True if post_id or normalized text already exists.

        For official feeds (USGS/GDACS), event updates keep the same post_id;
        when `allow_official_update=True`, callers can handle updates separately.
        """
        norm_text = self._normalize_for_hash(text)
        if not norm_text:
            return True

        text_hash = hashlib.md5(norm_text.encode("utf-8")).hexdigest()

        if text_hash in self._text_hash_cache:
            return True

        result = self.db.execute_query(
            "SELECT id FROM posts WHERE id = ? LIMIT 1", (post_id,)
        )
        if result:
            return True

        if not allow_official_update and hasattr(self.db, "has_text_hash"):
            if self.db.has_text_hash(text_hash):
                self._text_hash_cache.add(text_hash)
                return True

        self._text_hash_cache.add(text_hash)
        if len(self._text_hash_cache) > 10000:
            self._text_hash_cache.pop()

        return False
