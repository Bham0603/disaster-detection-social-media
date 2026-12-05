from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import geonamescache

from src.location.gazetteer import COUNTRY_ALIASES

try:
    import reverse_geocoder as rg
except ImportError:
    rg = None

DISTANCE_PREFIX_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:km|mi|miles)\s+[NSEW]{1,3}\s+of\s+",
    re.IGNORECASE,
)


def validate_coordinates(
    latitude: Any, longitude: Any
) -> Tuple[Optional[float], Optional[float]]:
    """Validate and round WGS84 coordinates. Rejects out-of-range, NaN, and (0,0)."""
    if latitude is None or longitude is None:
        return None, None
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return None, None

    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None, None
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return None, None

    return round(lat, 6), round(lon, 6)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))


class OfflineGeocoder:
    """Global offline geocoder & reverse-geocoder backed by geonamescache."""

    def __init__(self):
        self.gc = geonamescache.GeonamesCache()
        self.countries_raw = self.gc.get_countries()
        self.iso2_to_name: Dict[str, str] = {
            code.upper(): c["name"] for code, c in self.countries_raw.items()
        }
        self.iso3_to_name: Dict[str, str] = {
            c["iso3"].upper(): c["name"]
            for c in self.countries_raw.values()
            if c.get("iso3")
        }

        self.countries_by_name: Dict[str, Dict[str, Any]] = {
            c["name"].lower(): c for c in self.countries_raw.values()
        }
        for alias, canonical in COUNTRY_ALIASES.items():
            target = self.countries_by_name.get(canonical.lower())
            if target:
                self.countries_by_name[alias.lower()] = target

        self.us_states_by_name = {
            s["name"].lower(): s for s in self.gc.get_us_states().values()
        }
        self.us_states_by_code = {
            s["code"].lower(): s for s in self.gc.get_us_states().values()
        }

        self.cities_by_name_all: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.cities_by_name: Dict[str, Dict[str, Any]] = {}

        for city in self.gc.get_cities().values():
            name_lower = city["name"].lower()
            self.cities_by_name_all[name_lower].append(city)
            existing = self.cities_by_name.get(name_lower)
            if existing is None or city.get("population", 0) > existing.get("population", 0):
                self.cities_by_name[name_lower] = city

        for name_lower, candidates in self.cities_by_name_all.items():
            candidates.sort(key=lambda c: c.get("population", 0), reverse=True)

    def normalize_country(self, country_value: Optional[str]) -> Optional[str]:
        if not country_value:
            return None
        raw = str(country_value).strip()
        if not raw:
            return None
        upper = raw.upper()
        if upper in self.iso2_to_name:
            return self.iso2_to_name[upper]
        if upper in self.iso3_to_name:
            return self.iso3_to_name[upper]
        match = self.countries_by_name.get(raw.lower())
        if match:
            return match["name"]
        return raw

    def _pick_city(
        self,
        city_name: str,
        country_hint_iso: Optional[str] = None,
        us_state_hint: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        candidates = self.cities_by_name_all.get(city_name.lower())
        if not candidates:
            return None
        if country_hint_iso:
            filtered = [
                c for c in candidates if str(c.get("countrycode", "")).upper() == country_hint_iso.upper()
            ]
            if filtered:
                candidates = filtered
        if us_state_hint:
            filtered_state = [
                c for c in candidates if str(c.get("admin1code", "")).upper() == us_state_hint.upper()
            ]
            if filtered_state:
                candidates = filtered_state
        return candidates[0]

    def _detect_hints(self, parts: List[str]) -> Tuple[Optional[str], Optional[str]]:
        country_iso = None
        us_state_code = None
        for part in parts:
            p = part.strip().lower()
            if p in self.countries_by_name:
                country_iso = self.countries_by_name[p].get("iso")
            elif p in self.us_states_by_name:
                us_state_code = self.us_states_by_name[p].get("code")
                country_iso = country_iso or "US"
            elif p in self.us_states_by_code and len(parts) > 1:
                us_state_code = self.us_states_by_code[p].get("code")
                country_iso = country_iso or "US"
        return country_iso, us_state_code

    def geocode(
        self,
        normalized_name: str,
        context_locations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Resolve a location string (city, compound 'City, Country', or country) offline."""
        if not normalized_name or not str(normalized_name).strip():
            return {"geocoding_status": "failed_empty"}

        cleaned = DISTANCE_PREFIX_RE.sub("", str(normalized_name).strip())
        cleaned = re.sub(r"\b(?:near|in|of)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        lower = cleaned.lower()

        # Check direct country match first
        if lower in self.countries_by_name:
            country = self.countries_by_name[lower]
            return {
                "country": country.get("name"),
                "country_code": country.get("iso"),
                "state": None,
                "latitude": None,
                "longitude": None,
                "geocoding_status": "resolved_country",
            }

        # Handle compound strings like "Mumbai, Maharashtra, India" or "Tokyo, Japan"
        parts = [p.strip() for p in re.split(r"[,;/]+", cleaned) if p.strip()]
        hint_parts = list(parts)
        if context_locations:
            hint_parts.extend(context_locations)
        country_hint_iso, us_state_hint = self._detect_hints(hint_parts)

        # Try exact full string as city first
        city = self._pick_city(lower, country_hint_iso, us_state_hint)
        if not city and len(parts) > 1:
            for part in parts:
                p_low = part.lower()
                if p_low in self.countries_by_name or p_low in self.us_states_by_name:
                    continue
                city = self._pick_city(p_low, country_hint_iso, us_state_hint)
                if city:
                    break

        if city:
            lat, lon = validate_coordinates(city.get("latitude"), city.get("longitude"))
            cc = str(city.get("countrycode") or "").upper()
            country_name = self.iso2_to_name.get(cc, cc or None)
            state_name = None
            if cc == "US" and city.get("admin1code"):
                st = self.us_states_by_code.get(str(city["admin1code"]).lower())
                state_name = st["name"] if st else city.get("admin1code")
            return {
                "city": city.get("name"),
                "country": country_name,
                "country_code": cc or None,
                "state": state_name,
                "latitude": lat,
                "longitude": lon,
                "geocoding_status": "resolved_city" if lat is not None else "unresolved_offline",
            }

        # Fall back to country or US state within compound parts
        for part in reversed(parts):
            p_low = part.lower()
            if p_low in self.countries_by_name:
                country = self.countries_by_name[p_low]
                return {
                    "country": country.get("name"),
                    "country_code": country.get("iso"),
                    "state": None,
                    "latitude": None,
                    "longitude": None,
                    "geocoding_status": "resolved_country",
                }
            if p_low in self.us_states_by_name:
                state_obj = self.us_states_by_name[p_low]
                return {
                    "country": "United States",
                    "country_code": "US",
                    "state": state_obj.get("name"),
                    "latitude": None,
                    "longitude": None,
                    "geocoding_status": "resolved_region",
                }

        return {"geocoding_status": "unresolved_offline"}

    def reverse_lookup(self, latitude: float, longitude: float) -> Dict[str, Any]:
        """Resolve verified coordinates to nearest city/region/country when within 150 km."""
        lat, lon = validate_coordinates(latitude, longitude)
        if lat is None or lon is None or rg is None:
            return {"latitude": lat, "longitude": lon}

        try:
            results = rg.search((lat, lon), mode=1)
            if not results:
                return {"latitude": lat, "longitude": lon}
            res = results[0]
            res_lat = float(res["lat"])
            res_lon = float(res["lon"])
            dist_km = haversine_km(lat, lon, res_lat, res_lon)
            if dist_km > 150.0:
                # Far offshore / oceanic point — keep exact coords without misattributing a coastal city
                return {
                    "latitude": lat,
                    "longitude": lon,
                    "city": None,
                    "region": None,
                    "country": "International Waters / Offshore",
                }
            cc = str(res.get("cc") or "").upper()
            country_name = self.iso2_to_name.get(cc, cc or None)
            return {
                "latitude": lat,
                "longitude": lon,
                "city": res.get("name") or None,
                "region": res.get("admin1") or None,
                "country": country_name,
                "country_code": cc or None,
            }
        except Exception:
            return {"latitude": lat, "longitude": lon}
