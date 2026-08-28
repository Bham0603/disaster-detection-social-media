import geonamescache

class Gazetteer:
    """Validates normalized location names against an offline database."""
    
    def __init__(self):
        self.gc = geonamescache.GeonamesCache()
        
        # Build quick lookup sets
        self.countries = {c['name'].lower() for c in self.gc.get_countries().values()}
        # Some countries have alternate common names, e.g., US, USA, UK
        self.countries.update(["usa", "us", "uk", "united states", "united kingdom"])
        
        # Build cities set
        self.cities = {c['name'].lower() for c in self.gc.get_cities().values()}
        
        # US States
        self.us_states = {s['name'].lower() for s in self.gc.get_us_states().values()}

    def validate_location(self, normalized_name: str) -> bool:
        """
        Returns True if the name is found in the gazetteer database (country, city, or state).
        """
        return (normalized_name in self.countries or 
                normalized_name in self.cities or 
                normalized_name in self.us_states)

    def calculate_confidence(self, loc_dict: dict) -> float:
        """
        Calculates a simple confidence score for a location dictionary.
        Base score is the NER model's confidence.
        Boosted if it exists in the gazetteer.
        """
        base_confidence = loc_dict.get("ner_confidence", 0.5)
        normalized = loc_dict.get("location_normalized", "")
        
        # Check gazetteer
        in_gazetteer = self.validate_location(normalized)
        
        if in_gazetteer:
            # If the model thought it was a location AND it's in the gazetteer, highly confident.
            return min(1.0, base_confidence + 0.3)
        else:
            # Not in gazetteer, might be a small village, neighborhood, or a false positive.
            # Keep base confidence, or slight penalty depending on strictness.
            return max(0.0, base_confidence - 0.1)
