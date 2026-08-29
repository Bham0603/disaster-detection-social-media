import pytest
import pandas as pd
import numpy as np
from src.incident.incident_summarizer import IncidentSummarizer

@pytest.fixture
def mock_config():
    return {
        'aggregation': {
            'severity_aggregation': 'percentile_90',
            'urgency_aggregation': 'percentile_90'
        }
    }

def test_severity_boundaries(mock_config):
    summarizer = IncidentSummarizer(mock_config)
    
    assert summarizer.sev_engine.get_level(30.0) == "low"
    assert summarizer.sev_engine.get_level(49.5) == "moderate"
    assert summarizer.sev_engine.get_level(80.0) == "high"

def test_urgency_boundaries(mock_config):
    summarizer = IncidentSummarizer(mock_config)
    
    assert summarizer.urg_engine.get_level(30.0) == "normal"
    assert summarizer.urg_engine.get_level(65.0) == "important"
    assert summarizer.urg_engine.get_level(80.0) == "emergency"

def test_summarizer_level_consistency(mock_config):
    summarizer = IncidentSummarizer(mock_config)
    
    df = pd.DataFrame([
        {"id": "1", "text": "a", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, 
         "event": "E1", "humanitarian_category": "A", 
         "severity_score": 49.5, "urgency_score": 65.0,
         "informativeness_confidence": 0.9}
    ])
    labels = np.array([0])
    dist_matrix = np.zeros((1, 1))
    
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    incident = incidents[0]
    assert incident.severity == 49.5
    assert incident.severity_level == "moderate"
    assert incident.urgency == 65.0
    assert incident.urgency_level == "important"

def test_missing_location_fallback(mock_config):
    # Only 1 out of 10 has a location (10% < 20%) -> primary should be None
    summarizer = IncidentSummarizer(mock_config)
    
    data = []
    for i in range(10):
        data.append({
            "id": str(i), "text": "a", "primary_location": "London" if i == 0 else None, 
            "latitude": 51.5 if i == 0 else None, "longitude": -0.1 if i == 0 else None,
            "event": "E1", "humanitarian_category": "A", 
            "severity_score": 10, "urgency_score": 10,
            "informativeness_confidence": 0.9
        })
    df = pd.DataFrame(data)
    labels = np.zeros(10)
    dist_matrix = np.zeros((10, 10))
    
    incidents = summarizer.summarize(df, labels, dist_matrix)
    assert incidents[0].primary_location is None
    assert "London" in incidents[0].locations_ranked
    assert incidents[0].latitude is None

def test_conflicting_location_handling(mock_config):
    # 2 London, 1 Paris. (Total 3). London is 66% (>20%), so London is primary.
    summarizer = IncidentSummarizer(mock_config)
    
    df = pd.DataFrame([
        {"id": "1", "text": "a", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10, "informativeness_confidence": 0.9},
        {"id": "2", "text": "b", "primary_location": "London", "latitude": 51.6, "longitude": -0.2, "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10, "informativeness_confidence": 0.9},
        {"id": "3", "text": "c", "primary_location": "Paris", "latitude": 48.8, "longitude": 2.3, "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10, "informativeness_confidence": 0.9}
    ])
    labels = np.zeros(3)
    dist_matrix = np.zeros((3, 3))
    
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    assert incidents[0].primary_location == "London"
    assert incidents[0].locations_ranked["London"] == 2
    assert incidents[0].locations_ranked["Paris"] == 1

def test_representative_post_selection(mock_config):
    summarizer = IncidentSummarizer(mock_config)
    
    # All distance is 0, so centrality is identical.
    # Post 1 has high info confidence, severity, and urgency.
    # Post 2 has low everything.
    # Post 1 should be selected.
    
    df = pd.DataFrame([
        {"id": "1", "text": "IMPORTANT TWEET", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, 
         "event": "E1", "humanitarian_category": "A", 
         "severity_score": 100, "urgency_score": 100, "informativeness_confidence": 1.0},
        {"id": "2", "text": "bad tweet", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, 
         "event": "E1", "humanitarian_category": "A", 
         "severity_score": 0, "urgency_score": 0, "informativeness_confidence": 0.1}
    ])
    labels = np.zeros(2)
    dist_matrix = np.zeros((2, 2))
    
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    assert incidents[0].representative_text == "IMPORTANT TWEET"
