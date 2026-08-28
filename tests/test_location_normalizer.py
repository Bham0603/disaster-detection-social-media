import pytest
from src.location.location_normalizer import LocationNormalizer

def test_normalization_basic():
    normalizer = LocationNormalizer()
    assert normalizer.normalize_text("New York") == "new york"
    assert normalizer.normalize_text("Miami,") == "miami"
    assert normalizer.normalize_text(" London ") == "london"

def test_normalization_deduplication():
    normalizer = LocationNormalizer()
    locs = [
        {"text": "Miami", "type": "LOCATION"},
        {"text": "miami,", "type": "LOCATION"},
        {"text": "Florida", "type": "LOCATION"}
    ]
    
    result = normalizer.normalize_locations(locs)
    assert len(result) == 2
    normalized_texts = [r["location_normalized"] for r in result]
    assert "miami" in normalized_texts
    assert "florida" in normalized_texts
