import os
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple
import requests

from src.live.providers.base import LiveProvider
from src.live.schema import NormalizedPost

class XProvider(LiveProvider):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://api.twitter.com/2/tweets/search/recent"
        self.timeout = self.config.get('polling', {}).get('timeout_seconds', 10)
        self.bearer_token = os.environ.get("X_BEARER_TOKEN")

    def _get_headers(self):
        if not self.bearer_token:
            raise ValueError("X_BEARER_TOKEN environment variable is not set.")
        return {"Authorization": f"Bearer {self.bearer_token}"}

    def fetch_posts(self, query: str, limit: int = 10) -> List[NormalizedPost]:
        if not self.bearer_token:
            print("[X API] Missing credentials.")
            return []
            
        params = {
            "query": query,
            "max_results": min(limit, 100), # X API allows 10-100
            "tweet.fields": "created_at,lang,author_id,referenced_tweets",
            "expansions": "attachments.media_keys",
            "media.fields": "url,preview_image_url"
        }
        
        try:
            response = requests.get(self.base_url, headers=self._get_headers(), params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            
            tweets = data.get("data", [])
            includes = data.get("includes", {})
            media = {m["media_key"]: m for m in includes.get("media", [])}
            
            normalized = []
            for t in tweets:
                normalized.append(self._normalize_post(t, media))
                
            return normalized
            
        except Exception as e:
            print(f"[X API] Error fetching posts for query '{query}': {e}")
            return []

    def _normalize_post(self, raw: dict, media_map: dict) -> NormalizedPost:
        post_id = raw.get('id', '')
        author = raw.get('author_id', 'unknown')
        text = raw.get('text', '')
        
        from src.live.schema import parse_created_at
        
        created_at_str = raw.get('created_at')
        try:
            created_at = parse_created_at(created_at_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        media_urls = []
        attachments = raw.get('attachments', {})
        if 'media_keys' in attachments:
            for mk in attachments['media_keys']:
                m = media_map.get(mk, {})
                if 'url' in m:
                    media_urls.append(m['url'])
                elif 'preview_image_url' in m:
                    media_urls.append(m['preview_image_url'])

        post_url = f"https://twitter.com/i/web/status/{post_id}" if post_id else None
        
        is_repost = False
        referenced = raw.get('referenced_tweets', [])
        for ref in referenced:
            if ref.get('type') == 'retweeted':
                is_repost = True
                break

        return NormalizedPost(
            post_id=post_id,
            source="x_api",
            author_id_or_handle=author,
            text=text,
            created_at=created_at,
            language=raw.get('lang', 'en'),
            post_url=post_url,
            media_urls=media_urls,
            is_repost=is_repost,
            raw_payload_reference=raw
        )

    def health_check(self) -> Tuple[bool, str]:
        if not self.bearer_token:
            return False, "Missing X_BEARER_TOKEN"
        try:
            response = requests.get(self.base_url, headers=self._get_headers(), params={"query": "test", "max_results": 10}, timeout=5)
            response.raise_for_status()
            return True, "X API is healthy"
        except Exception as e:
            return False, f"X API health check failed: {e}"
