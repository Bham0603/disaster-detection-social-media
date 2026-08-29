from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
from src.live.schema import NormalizedPost

class LiveProvider(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def fetch_posts(self, query: str, limit: int = 20) -> List[NormalizedPost]:
        """Fetch posts for a given query and return normalized posts."""
        pass

    @abstractmethod
    def health_check(self) -> Tuple[bool, str]:
        """Return (is_healthy, message)."""
        pass
