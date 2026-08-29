import hashlib
import re

class Deduplicator:
    def __init__(self, db):
        self.db = db
        self._text_hash_cache = set()
        
        # Load existing hashes to memory if needed, but since we have DB, we can query it.
        # However, text hash isn't explicitly in DB. We'll cache locally for the current run, 
        # but rely on DB's post_id primary key for source+id uniqueness.
        
    def _normalize_for_hash(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'[^a-z0-9]', '', text)
        return text

    def is_duplicate(self, post_id: str, text: str) -> bool:
        """
        Check if post is duplicate based on exact text match or ID match.
        Note: ID match is handled by DB insert attempt, so this primarily checks text.
        """
        norm_text = self._normalize_for_hash(text)
        if not norm_text:
            return True # Empty text is considered duplicate/noise
            
        text_hash = hashlib.md5(norm_text.encode('utf-8')).hexdigest()
        
        if text_hash in self._text_hash_cache:
            return True
            
        # Check DB for same post_id (in case of restart)
        # We can optimize this by relying on insert failure, but text hash is needed anyway.
        result = self.db.execute_query("SELECT id FROM posts WHERE id=?", (post_id,))
        if result:
            return True
            
        self._text_hash_cache.add(text_hash)
        # Cap cache size to avoid memory bloat
        if len(self._text_hash_cache) > 10000:
            # simple eviction
            self._text_hash_cache.pop()
            
        return False
