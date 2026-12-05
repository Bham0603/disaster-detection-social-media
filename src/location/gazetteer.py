from __future__ import annotations

import geonamescache

COUNTRY_ALIASES = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "great britain": "United Kingdom",
    "britain": "United Kingdom",
    "england": "United Kingdom",
    "uae": "United Arab Emirates",
    "turkey": "Turkey",
    "turkiye": "Turkey",
    "türkiye": "Turkey",
    "south korea": "South Korea",
    "republic of korea": "South Korea",
    "north korea": "North Korea",
    "russia": "Russia",
    "russian federation": "Russia",
    "vietnam": "Vietnam",
    "viet nam": "Vietnam",
    "iran": "Iran",
    "taiwan": "Taiwan",
    "syria": "Syria",
    "tanzania": "Tanzania",
    "venezuela": "Venezuela",
    "bolivia": "Bolivia",
    "laos": "Laos",
    "czechia": "Czechia",
    "czech republic": "Czechia",
    "myanmar": "Myanmar",
    "burma": "Myanmar",
    "dr congo": "Democratic Republic of the Congo",
    "drc": "Democratic Republic of the Congo",
}


class Gazetteer:
    """Validates normalized location names against an offline global gazetteer."""

    def __init__(self):
        self.gc = geonamescache.GeonamesCache()
        self.countries_by_iso = self.gc.get_countries()
        self.iso3_to_name = {
            c.get("iso3", "").upper(): c["name"]
            for c in self.countries_by_iso.values()
            if c.get("iso3")
        }
        self.iso2_to_name = {
            code.upper(): c["name"] for code, c in self.countries_by_iso.items()
        }

        self.countries = {c["name"].lower() for c in self.countries_by_iso.values()}
        self.countries.update(COUNTRY_ALIASES.keys())

        self.cities = {c["name"].lower() for c in self.gc.get_cities().values()}
        self.us_states = {s["name"].lower() for s in self.gc.get_us_states().values()}
        self.us_state_codes = {
            s["code"].lower(): s["name"] for s in self.gc.get_us_states().values()
        }

    def resolve_country_name(self, value: str | None) -> str | None:
        if not value:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        upper = cleaned.upper()
        if upper in self.iso2_to_name:
            return self.iso2_to_name[upper]
        if upper in self.iso3_to_name:
            return self.iso3_to_name[upper]
        lower = cleaned.lower()
        if lower in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[lower]
        for c in self.countries_by_iso.values():
            if c["name"].lower() == lower:
                return c["name"]
        return cleaned

    def validate_location(self, normalized_name: str) -> bool:
        """Return True if the name exists in the gazetteer (country, city, or US state)."""
        if not normalized_name:
            return False
        name = normalized_name.strip().lower()
        return (
            name in self.countries
            or name in self.cities
            or name in self.us_states
        )

    def calculate_confidence(self, loc_dict: dict) -> float:
        """Compute location confidence boosted by gazetteer verification."""
        base_confidence = float(loc_dict.get("ner_confidence", 0.5))
        normalized = str(loc_dict.get("location_normalized", "")).lower()

        if self.validate_location(normalized):
            return min(1.0, base_confidence + 0.3)
        return max(0.0, base_confidence - 0.1)
