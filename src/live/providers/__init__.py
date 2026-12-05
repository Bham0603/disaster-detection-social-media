from __future__ import annotations

from typing import Any, Dict

from src.live.providers.base import LiveProvider
from src.live.providers.bluesky import BlueskyProvider
from src.live.providers.gdacs import GDACSProvider
from src.live.providers.nasa_firms import NASAFIRMSProvider
from src.live.providers.reliefweb import ReliefWebProvider
from src.live.providers.usgs import USGSEarthquakeProvider
from src.live.providers.x_api import XProvider

PROVIDER_REGISTRY = {
    "bluesky": BlueskyProvider,
    "x": XProvider,
    "x_api": XProvider,
    "usgs": USGSEarthquakeProvider,
    "gdacs": GDACSProvider,
    "nasa_firms": NASAFIRMSProvider,
    "reliefweb": ReliefWebProvider,
}


def create_provider(name: str, config: Dict[str, Any]) -> LiveProvider:
    key = (name or "").strip().lower()
    if key not in PROVIDER_REGISTRY:
        raise ValueError(f"Unknown provider: {name}")
    return PROVIDER_REGISTRY[key](config)
