import pytest
from src.location.geocoder import OfflineGeocoder
from src.location.gazetteer import Gazetteer

def test_geocoder_city():
    geo = OfflineGeocoder()
    res = geo.geocode("london")
    assert res["geocoding_status"] == "resolved_city"
    assert res["latitude"] is not None
    assert res["longitude"] is not None

def test_geocoder_country():
    geo = OfflineGeocoder()
    res = geo.geocode("spain")
    assert res["geocoding_status"] == "resolved_country"
    assert res["country"] == "Spain"

def test_geocoder_failure():
    geo = OfflineGeocoder()
    res = geo.geocode("notarealplace123")
    assert res["geocoding_status"] == "unresolved_offline"

def test_gazetteer_validation():
    gaz = Gazetteer()
    assert gaz.validate_location("london") is True
    assert gaz.validate_location("spain") is True
    assert gaz.validate_location("florida") is True
    assert gaz.validate_location("fakeplace123") is False

def test_gazetteer_confidence():
    gaz = Gazetteer()
    
    # Valid location
    loc_valid = {"ner_confidence": 0.8, "location_normalized": "miami"}
    conf_valid = gaz.calculate_confidence(loc_valid)
    assert conf_valid > 0.8 # should be boosted
    
    # Invalid location
    loc_invalid = {"ner_confidence": 0.8, "location_normalized": "fakeplace123"}
    conf_invalid = gaz.calculate_confidence(loc_invalid)
    assert conf_invalid < 0.8 # should be penalized
