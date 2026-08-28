import pytest
from src.severity.urgency_engine import UrgencyEngine

def test_urgency_monotonicity():
    """Ensure that adding emergency signals does not decrease the urgency score."""
    engine = UrgencyEngine()
    
    # Base signals
    signals_base = {
        "humanitarian_prediction": "requests_or_needs",
        "has_emergency_keywords": False
    }
    score_base, _, _ = engine.calculate_urgency(signals_base)
    
    # With emergency
    signals_emg = {
        "humanitarian_prediction": "requests_or_needs",
        "has_emergency_keywords": True
    }
    score_emg, _, _ = engine.calculate_urgency(signals_emg)
    
    assert score_emg > score_base

def test_urgency_levels():
    """Test boundary checks for urgency levels."""
    engine = UrgencyEngine()
    assert engine.get_level(10) == "normal"
    assert engine.get_level(50) == "important"
    assert engine.get_level(80) == "emergency"
    assert engine.get_level(150) == "emergency" # Handles over 100 correctly

def test_not_informative_cap():
    engine = UrgencyEngine()
    
    signals = {
        "informativeness_prediction": "not_informative",
        "humanitarian_prediction": "requests_or_needs",
        "has_emergency_keywords": True # Should be a very high score
    }
    
    score, level, _ = engine.calculate_urgency(signals)
    # The score should be capped at 30
    assert score <= 30
    assert level == "normal"
