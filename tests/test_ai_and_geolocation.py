from datetime import datetime, timezone

import pytest

from src.live.classifier import DisasterNLPClassifier
from src.live.database import LiveDatabase
from src.live.incident_assignment import IncidentAssigner
from src.live.live_processor import LiveProcessor
from src.live.schema import NormalizedPost
from src.location.geocoder import OfflineGeocoder, validate_coordinates


def test_coordinate_validation():
    assert validate_coordinates(35.6895, 139.6917) == (35.6895, 139.6917)
    assert validate_coordinates(91.0, 10.0) == (None, None)
    assert validate_coordinates(10.0, 181.0) == (None, None)
    assert validate_coordinates(float("nan"), 10.0) == (None, None)
    assert validate_coordinates(0.0, 0.0) == (None, None)
    assert validate_coordinates("bad", "coords") == (None, None)


def test_global_geocoder_coverage_and_disambiguation():
    geo = OfflineGeocoder()

    # Global regions: India, US, Japan, Nepal, China, Indonesia, Philippines, Australia, Europe, Africa, South America
    samples = [
        ("Mumbai, Maharashtra, India", "India"),
        ("15 km SE of Tokyo, Japan", "Japan"),
        ("Kathmandu, Nepal", "Nepal"),
        ("Beijing, China", "China"),
        ("Jakarta, Indonesia", "Indonesia"),
        ("Manila, Philippines", "Philippines"),
        ("Sydney, Australia", "Australia"),
        ("Paris, France", "France"),
        ("Nairobi, Kenya", "Kenya"),
        ("Santiago, Chile", "Chile"),
        ("Miami, Florida", "United States"),
    ]
    for place, expected_country in samples:
        res = geo.geocode(place)
        assert res["geocoding_status"] == "resolved_city", f"Failed city resolve for {place}"
        assert res["country"] == expected_country
        assert res["latitude"] is not None
        assert res["longitude"] is not None

    # Disambiguation: London, Canada vs London, UK
    ca = geo.geocode("London, Canada")
    uk = geo.geocode("London")
    assert ca["country"] == "Canada"
    assert uk["country"] == "United Kingdom"

    # Country-only resolves country without inventing coordinates
    jp = geo.geocode("Japan")
    assert jp["geocoding_status"] == "resolved_country"
    assert jp["country"] == "Japan"
    assert jp["latitude"] is None


def test_classifier_distinguishes_real_disasters_from_false_positives():
    clf = DisasterNLPClassifier()
    assert clf.model_backend in {
        "distilbert_transformer",
        "classical_tfidf_lr",
        "rule_heuristic_fallback",
    }

    real_cases = [
        ("Flash flood hits Nairobi streets, cars submerged and residents rescued", "flash_flood"),
        ("Severe wildfire spreading near Sydney, evacuation order issued", "wildfire"),
        ("Typhoon makes landfall in Manila, Philippines causing power outage", "typhoon"),
        ("Volcanic eruption sends ash plume above Indonesia village", "volcanic_eruption"),
        ("Building collapse in Cairo leaves residents trapped, rescue underway", "building_collapse"),
        ("Chemical spill after train derailment forces evacuations in Ohio", "industrial_accident"),
        ("Landslide blocked mountain highway near Kathmandu, Nepal", "landslide"),
    ]
    for text, expected_type in real_cases:
        res = clf.classify(text, text)
        assert res.informativeness == "informative", f"Expected informative for: {text}"
        assert res.report_category == "actual_disaster_report"
        assert res.disaster_type == expected_type

    false_positives = [
        ("My inbox is flooded with emails today!", "irrelevant"),
        ("This new album is pure fire tonight", "irrelevant"),
        ("Political earthquake shakes election polls", "irrelevant"),
        ("False alarm! The tsunami alert was a test message", "false_alarm"),
        ("Join our annual earthquake preparedness drill tomorrow", "disaster_preparedness"),
        ("10 years ago today we remember the 2011 tsunami anniversary", "historical_discussion"),
        ("flood", "general_news"),  # single word with no situational cues
        ("earthquake", "general_news"),
    ]
    for text, expected_cat in false_positives:
        res = clf.classify(text, text)
        assert res.informativeness == "not_informative", f"Should reject FP: {text}"
        assert res.report_category == expected_cat


def test_live_processor_official_usgs_and_distance_guard(tmp_path):
    cfg = {"processing": {"similarity_threshold": 0.50}, "filters": {"minimum_confidence": 0.50}}
    proc = LiveProcessor(cfg)
    db = LiveDatabase(str(tmp_path / "live.db"))
    assigner = IncidentAssigner(db, cfg)

    try:
        now = datetime.now(timezone.utc)
        eq_jp = NormalizedPost(
            post_id="usgs_jp1",
            external_post_id="jp1",
            source="usgs",
            author_id_or_handle="USGS",
            text="USGS reported M 6.1 - 15 km SE of Tokyo, Japan",
            created_at=now,
            post_url="https://earthquake.usgs.gov/earthquakes/eventpage/jp1",
            is_official_source=True,
            verification_status="official_verified",
            provider_metadata={
                "external_event_id": "jp1",
                "title": "M 6.1 - 15 km SE of Tokyo, Japan",
                "disaster_type": "earthquake",
                "place": "15 km SE of Tokyo, Japan",
                "latitude": 35.60,
                "longitude": 139.80,
                "severity_score": 72.0,
                "severity_level": "high",
                "urgency_score": 70.0,
                "urgency_level": "emergency",
                "confidence": 0.99,
            },
        )
        eq_cl = NormalizedPost(
            post_id="usgs_cl1",
            external_post_id="cl1",
            source="usgs",
            author_id_or_handle="USGS",
            text="USGS reported M 6.0 - 20 km W of Santiago, Chile",
            created_at=now,
            post_url="https://earthquake.usgs.gov/earthquakes/eventpage/cl1",
            is_official_source=True,
            verification_status="official_verified",
            provider_metadata={
                "external_event_id": "cl1",
                "title": "M 6.0 - 20 km W of Santiago, Chile",
                "disaster_type": "earthquake",
                "place": "20 km W of Santiago, Chile",
                "latitude": -33.45,
                "longitude": -70.85,
                "severity_score": 70.0,
                "severity_level": "high",
                "urgency_score": 68.0,
                "urgency_level": "emergency",
                "confidence": 0.99,
            },
        )

        res_jp = proc.process_post(eq_jp)
        res_cl = proc.process_post(eq_cl)
        assert res_jp["country"] == "Japan"
        assert res_cl["country"] == "Chile"

        db.insert_post(eq_jp.model_dump())
        db.insert_post(eq_cl.model_dump())
        inc1, act1 = assigner.assign(res_jp, now)
        inc2, act2 = assigner.assign(res_cl, now)
        assert act1 == "CREATED"
        assert act2 == "CREATED"
        assert inc1 != inc2  # Distant earthquakes must never merge

        # Updating same external_event_id updates existing incident cleanly
        inc1_again, act1_again = assigner.assign(res_jp, now)
        assert act1_again == "UPDATED"
        assert inc1_again == inc1
    finally:
        db.close()
