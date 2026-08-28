"""Named Entity Recognition for Location Extraction using Hugging Face pipelines."""

from transformers import pipeline
import logging

logger = logging.getLogger(__name__)

class LocationNER:
    """Extracts Location entities from text using a pre-trained NER model."""
    
    def __init__(self, model_name: str = "dslim/bert-base-NER"):
        """
        Initializes the NER pipeline.
        dslim/bert-base-NER is trained on CoNLL-2003 and extracts LOC, PER, ORG, MISC.
        """
        logger.info(f"Loading NER model '{model_name}'... (This may take a moment)")
        # aggregation_strategy="simple" automatically merges B-LOC and I-LOC into a single word
        self.ner_pipeline = pipeline("ner", model=model_name, aggregation_strategy="simple")
        logger.info("NER model loaded successfully.")

    def extract_locations(self, text: str) -> list[dict]:
        """
        Extracts entities of type 'LOC' (Location) from the text.
        Returns a list of dictionaries with 'entity', 'word', 'start', 'end', 'score'.
        """
        if not text or not text.strip():
            return []
            
        try:
            # TokenClassification pipelines typically don't accept truncation directly via kwargs in some versions.
            # However, bert-base usually has a max length of 512 implicitly via its tokenizer.
            # Since social media posts are short, we don't need explicit truncation here.
            entities = self.ner_pipeline(text)
        except Exception as e:
            logger.error(f"Error extracting NER for text: {text[:50]}... Error: {e}")
            return []

        locations = []
        for ent in entities:
            # We only care about Locations (LOC). Some models might output 'GPE', but dslim/bert-base-NER uses 'LOC'
            if ent.get('entity_group') == 'LOC' or ent.get('entity') == 'LOC':
                # Convert entity to string form
                word = ent.get('word', '').strip()
                if word:
                    locations.append({
                        "text": word,
                        "type": "LOCATION",
                        "start": ent.get('start'),
                        "end": ent.get('end'),
                        "ner_confidence": float(ent.get('score', 0.0))
                    })
                    
        return locations
