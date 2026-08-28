import geonamescache

class OfflineGeocoder:
    """Provides coordinates for locations using the offline geonamescache."""
    
    def __init__(self):
        self.gc = geonamescache.GeonamesCache()
        self.countries_by_name = {c['name'].lower(): c for c in self.gc.get_countries().values()}
        
        # For cities, there might be multiple cities with the same name.
        # We index by name and pick the one with the highest population for resolving ambiguities simply.
        self.cities_by_name = {}
        for c in self.gc.get_cities().values():
            name = c['name'].lower()
            if name not in self.cities_by_name:
                self.cities_by_name[name] = c
            else:
                # If already exists, keep the one with higher population
                if c.get('population', 0) > self.cities_by_name[name].get('population', 0):
                    self.cities_by_name[name] = c

    def geocode(self, normalized_name: str) -> dict:
        """
        Attempts to resolve the location name to a latitude/longitude point.
        Returns a dictionary with country, lat, lng, and status.
        """
        if not normalized_name:
            return {"geocoding_status": "failed_empty"}

        # Check country first
        if normalized_name in self.countries_by_name:
            country = self.countries_by_name[normalized_name]
            # Country data usually doesn't have a single lat/long center in geonamescache by default
            # but some bounding box or we can just return country name. We will leave lat/lng blank for country
            # or try to find capital. We will just return country code.
            return {
                "country": country.get("name"),
                "latitude": None,
                "longitude": None,
                "geocoding_status": "resolved_country"
            }

        # Check cities
        if normalized_name in self.cities_by_name:
            city = self.cities_by_name[normalized_name]
            return {
                "country": city.get("countrycode"),
                "latitude": city.get("latitude"),
                "longitude": city.get("longitude"),
                "geocoding_status": "resolved_city"
            }

        return {"geocoding_status": "unresolved_offline"}
