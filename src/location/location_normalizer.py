import re
import string

class LocationNormalizer:
    """Normalizes extracted location text."""
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Lowercases, strips leading/trailing punctuation, and normalizes whitespace.
        """
        if not text:
            return ""
            
        # Lowercase
        normalized = text.lower()
        
        # Replace subword artifacts from wordpiece tokenization if they leaked out
        # (Usually aggregation_strategy="simple" handles this, but just in case)
        normalized = normalized.replace(" ##", "").replace("##", "")
        
        # Strip leading/trailing punctuation (like trailing commas from sentences)
        normalized = normalized.strip(string.punctuation + " ")
        
        # Normalize internal whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        return normalized

    def normalize_locations(self, locations: list[dict]) -> list[dict]:
        """
        Normalizes a list of extracted location dicts and removes exact duplicates.
        """
        normalized_list = []
        seen = set()
        
        for loc in locations:
            original = loc["text"]
            normalized_text = self.normalize_text(original)
            
            if not normalized_text:
                continue
                
            # Deduplicate based on the normalized text
            if normalized_text not in seen:
                seen.add(normalized_text)
                
                # Copy the dictionary and add normalized field
                loc_copy = loc.copy()
                loc_copy["location_normalized"] = normalized_text
                normalized_list.append(loc_copy)
                
        return normalized_list
