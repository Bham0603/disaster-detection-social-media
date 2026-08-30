import pandas as pd
from app.services.incident_provider import IncidentProvider

def test_search_incidents(tmp_path):
    csv_path = tmp_path / "mock.csv"
    df = pd.DataFrame([
        {"incident_id": 1, "severity_level": "high", "disaster_event": "flood", "confidence": 0.9, "post_count": 10, "representative_text": "flood here", "primary_location": "city A"},
        {"incident_id": 2, "severity_level": "low", "disaster_event": "fire", "confidence": 0.4, "post_count": 2, "representative_text": "fire here", "primary_location": "city B"}
    ])
    df.to_csv(csv_path, index=False)
    
    provider = IncidentProvider(config={'paths': {'incident_data': str(csv_path)}})
    
    # Filter by severity
    res = provider.search_incidents({'severity_levels': ['high']})
    assert len(res) == 1
    assert str(res.iloc[0]['incident_id']) == '1'
    
    # Filter by confidence
    res = provider.search_incidents({'min_confidence': 0.5})
    assert len(res) == 1
    
    # Filter by search text
    res = provider.search_incidents({'search_text': 'flood'})
    assert len(res) == 1
    
    # Empty filters
    res = provider.search_incidents({})
    assert len(res) == 2
