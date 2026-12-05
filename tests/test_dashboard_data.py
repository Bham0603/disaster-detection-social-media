import pytest
import pandas as pd
from app.services.incident_provider import IncidentProvider

def test_incident_provider_no_file():
    # Provide a config that points to a non-existent file
    provider = IncidentProvider(config={'paths': {'incident_data': 'nonexistent.csv'}})
    df = provider.get_incidents()
    assert df.empty

def test_incident_provider_load(tmp_path):
    # Mock a CSV file
    csv_path = tmp_path / "mock_incidents.csv"
    mock_df = pd.DataFrame([
        {"incident_id": 1, "latitude": 40.0, "longitude": -70.0, "confidence": None, "humanitarian_category": "A"},
        {"incident_id": 2, "latitude": None, "longitude": None, "confidence": 0.9}
    ])
    mock_df.to_csv(csv_path, index=False)
    
    provider = IncidentProvider(config={'paths': {'incident_data': str(csv_path)}})
    df = provider.get_incidents()
    
    assert not df.empty
    assert len(df) == 2
    # Verify missing fields are preserved as nulls
    assert pd.isna(df.loc[0, 'confidence'])
    assert pd.isna(df.loc[1, 'humanitarian_category'])
    
    # Check geocoding triggered on valid coords
    assert 'country' in df.columns
    assert 'region' in df.columns


def test_default_dashboard_dataset_is_available_and_explicitly_demo():
    provider = IncidentProvider()
    df = provider.get_incidents()
    assert len(df) >= 1
    assert df["status"].eq("DEMO").all()
    assert df["incident_id"].str.startswith("DEMO-").all()
