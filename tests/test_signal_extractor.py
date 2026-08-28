import pytest
from src.severity.signal_extractor import SignalExtractor, word_to_num

def test_word_to_num():
    assert word_to_num("one") == 1
    assert word_to_num("10") == 10
    assert word_to_num("Three") == 3
    assert word_to_num("unknown") == 0

def test_casualty_extraction():
    extractor = SignalExtractor()
    
    text1 = "There are 10 dead after the explosion."
    signals = extractor.extract_signals(text1)
    assert signals["casualty_count"] == 10
    assert signals["casualty_count_gt_0"] is True

    text2 = "Three people dead in the crash."
    signals = extractor.extract_signals(text2)
    assert signals["casualty_count"] == 3

    text3 = "No one was hurt."
    signals = extractor.extract_signals(text3)
    assert signals["casualty_count"] == 0

def test_evacuation_extraction():
    extractor = SignalExtractor()
    
    text = "Over 500 evacuated from the building."
    signals = extractor.extract_signals(text)
    assert signals["evacuation_count"] == 500

def test_keyword_extraction():
    extractor = SignalExtractor()
    
    text = "We are trapped under the rubble. Need rescue immediately!"
    signals = extractor.extract_signals(text)
    assert signals["has_emergency_keywords"] is True
    assert signals["has_damage_keywords"] is True # rubble

    text_no_match = "We are going to the mall."
    signals = extractor.extract_signals(text_no_match)
    assert signals["has_emergency_keywords"] is False
    assert signals["has_damage_keywords"] is False
