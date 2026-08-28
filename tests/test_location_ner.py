import pytest
from src.location.ner_extractor import LocationNER

# This test requires loading the NER model, so it might be slow.
# Consider marking it with @pytest.mark.slow if a test suite grows large.
@pytest.fixture(scope="module")
def ner_model():
    return LocationNER()

def test_simple_city(ner_model):
    text = "Evacuations happening in Miami."
    locs = ner_model.extract_locations(text)
    assert any(l["text"] == "Miami" for l in locs)
    
def test_multi_word_city(ner_model):
    text = "The hurricane hit New York hard."
    locs = ner_model.extract_locations(text)
    assert any(l["text"] == "New York" for l in locs)

def test_multiple_locations(ner_model):
    text = "Flight from London to Paris."
    locs = ner_model.extract_locations(text)
    texts = [l["text"] for l in locs]
    assert "London" in texts
    assert "Paris" in texts

def test_person_ambiguity(ner_model):
    # Hopefully the model knows Jordan here is a person.
    text = "Jordan went to the store."
    locs = ner_model.extract_locations(text)
    texts = [l["text"] for l in locs]
    # It might extract it if the model is weak, but bert-base-ner usually gets this.
    assert "Jordan" not in texts

def test_empty_text(ner_model):
    assert ner_model.extract_locations("") == []
    assert ner_model.extract_locations(None) == []
