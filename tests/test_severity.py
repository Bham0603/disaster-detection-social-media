import pytest
from src.severity.rule_engine import SeverityEngine

def test_severity_monotonicity():
    """Ensure that adding casualty counts does not decrease the severity score."""
    engine = SeverityEngine()
    
    # Base signals
    signals_base = {
        "humanitarian_prediction": "injured_or_dead_people",
        "humanitarian_confidence": 0.9,
        "casualty_count_gt_0": False
    }
    score_base, _, _ = engine.calculate_severity(signals_base)
    
    # With casualties
    signals_casualty = {
        "humanitarian_prediction": "injured_or_dead_people",
        "humanitarian_confidence": 0.9,
        "casualty_count_gt_0": True
    }
    score_cas, _, _ = engine.calculate_severity(signals_casualty)
    
    assert score_cas > score_base

def test_severity_levels():
    """Test boundary checks for severity levels."""
    engine = SeverityEngine()
    assert engine.get_level(10) == "low"
    assert engine.get_level(50) == "moderate"
    assert engine.get_level(80) == "high"
    assert engine.get_level(150) == "high" # Handles over 100 correctly

def test_not_informative_cap():
    engine = SeverityEngine()
    
    signals = {
        "informativeness_prediction": "not_informative",
        "humanitarian_prediction": "injured_or_dead_people",
        "humanitarian_confidence": 0.9,
        "casualty_count_gt_0": True # Should be a very high score
    }
    
    score, level, _ = engine.calculate_severity(signals)
    # The score should be capped at 30
    assert score <= 30
    assert level == "low"
