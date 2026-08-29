import pandas as pd
from app.map_data import prepare_map_records
from app.components.map_view import get_marker_color

def test_prepare_map_records():
    df = pd.DataFrame([
        {"incident_id": 1, "latitude": 40.0, "longitude": -70.0},
        {"incident_id": 2, "latitude": None, "longitude": None},
        {"incident_id": 3, "latitude": 10.0, "longitude": 20.0}
    ])
    
    mappable_df, mapped, unmapped, coverage = prepare_map_records(df)
    
    assert mapped == 2
    assert unmapped == 1
    assert len(mappable_df) == 2
    assert coverage == (2/3) * 100.0

def test_get_marker_color():
    assert get_marker_color('high', 'normal') == 'red'
    assert get_marker_color('low', 'emergency') == 'red'
    assert get_marker_color('moderate', 'important') == 'orange'
    assert get_marker_color('low', 'normal') == 'lightgreen'
