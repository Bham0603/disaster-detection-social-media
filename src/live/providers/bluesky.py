import urllib.parse
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple
import requests

from src.live.providers.base import LiveProvider
from src.live.schema import NormalizedPost

class BlueskyProvider(LiveProvider):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://public.api.bsky.app/xrpc/app.bsky.feed.searchPosts"
        self.timeout = self.config.get('polling', {}).get('timeout_seconds', 10)

    def fetch_posts(self, query: str, limit: int = 20) -> List[NormalizedPost]:
        params = {
            "q": query,
            "limit": limit
        }
        try:
            response = requests.get(self.base_url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            posts = data.get("posts", [])
            return [self._normalize_post(p) for p in posts if p]
        except Exception as e:
            print(f"[Bluesky] Error fetching posts for query '{query}': {e}")
            return []

    def _normalize_post(self, raw: dict) -> NormalizedPost:
        post_id = raw.get('uri', '')
        author = raw.get('author', {}).get('handle', 'unknown')
        record = raw.get('record', {})
        text = record.get('text', '')
        
        from src.live.schema import parse_created_at
        
        created_at_str = record.get('createdAt')
        try:
            created_at = parse_created_at(created_at_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)
        media_urls = []
        embed = raw.get('embed', {})
        if embed.get('$type') == 'app.bsky.embed.images#view':
            images = embed.get('images', [])
            for img in images:
                if 'thumb' in img:
                    media_urls.append(img['thumb'])
                elif 'fullsize' in img:
                    media_urls.append(img['fullsize'])

        post_url = None
        if post_id and author:
            # Example uri: at://did:plc:xxx/app.bsky.feed.post/yyy
            parts = post_id.split('/')
            if len(parts) >= 3:
                rkey = parts[-1]
                post_url = f"https://bsky.app/profile/{author}/post/{rkey}"

        is_repost = False
        # In Bluesky search, posts are usually not just bare reposts unless embed is record, but we'll default to False

        return NormalizedPost(
            post_id=post_id,
            source="bluesky",
            author_id_or_handle=author,
            text=text,
            created_at=created_at,
            language=None, # Lang is technically available but often omitted or array in Bsky
            post_url=post_url,
            media_urls=media_urls,
            is_repost=is_repost,
            raw_payload_reference=raw
        )

    def health_check(self) -> Tuple[bool, str]:
        try:
            response = requests.get(self.base_url + "?q=test&limit=1", timeout=5)
            response.raise_for_status()
            return True, "Bluesky Public API is healthy"
        except Exception as e:
            return False, f"Bluesky API health check failed: {e}"
