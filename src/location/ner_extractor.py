"""Named Entity Recognition for Location Extraction with offline gazetteer fallback."""

from __future__ import annotations

import logging
import re

from transformers import pipeline

from src.location.gazetteer import Gazetteer

logger = logging.getLogger(__name__)

# Common false-positive tokens NER sometimes tags in disaster tweets
NON_LOCATION_STOPWORDS = {
    "rt",
    "via",
    "breaking",
    "urgent",
    "alert",
    "news",
    "earthquake",
    "flood",
    "flooding",
    "wildfire",
    "hurricane",
    "typhoon",
    "cyclone",
    "tsunami",
    "landslide",
    "emergency",
    "http",
    "https",
}


_NER_PIPELINE_CACHE: dict[str, object] = {}


class LocationNER:
    """Extracts Location entities from text using NER with gazetteer fallback."""

    def __init__(self, model_name: str = "dslim/bert-base-NER"):
        self.model_name = model_name
        self.ner_pipeline = _NER_PIPELINE_CACHE.get(model_name)
        self.gazetteer = Gazetteer()

        if self.ner_pipeline is None:
            try:
                logger.info("Loading NER model '%s'...", model_name)
                try:
                    self.ner_pipeline = pipeline(
                        "ner",
                        model=model_name,
                        aggregation_strategy="simple",
                        model_kwargs={"local_files_only": True},
                    )
                except Exception:
                    self.ner_pipeline = pipeline(
                        "ner", model=model_name, aggregation_strategy="simple"
                    )
                _NER_PIPELINE_CACHE[model_name] = self.ner_pipeline
                logger.info("NER model loaded successfully.")
            except Exception as exc:
                logger.warning(
                    "NER model '%s' unavailable (%s); falling back to gazetteer phrase matching.",
                    model_name,
                    exc,
                )

    def _gazetteer_fallback(self, text: str) -> list[dict]:
        """Deterministic fallback extractor when transformer NER is unavailable."""
        candidates = re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}\b", text)
        matches = []
        seen = set()
        for cand in candidates:
            low = cand.lower()
            if low in seen or low in NON_LOCATION_STOPWORDS:
                continue
            if self.gazetteer.validate_location(low):
                seen.add(low)
                matches.append(
                    {
                        "text": cand,
                        "type": "LOCATION",
                        "start": text.find(cand),
                        "end": text.find(cand) + len(cand),
                        "ner_confidence": 0.72,
                    }
                )
        return matches

    def extract_locations(self, text: str) -> list[dict]:
        """Extract LOC entities from text."""
        if not text or not str(text).strip():
            return []

        if self.ner_pipeline is None:
            return self._gazetteer_fallback(text)

        try:
            entities = self.ner_pipeline(text)
        except Exception as exc:
            logger.error("Error extracting NER for text: %s... Error: %s", text[:50], exc)
            return self._gazetteer_fallback(text)

        locations = []
        for ent in entities:
            if ent.get("entity_group") == "LOC" or ent.get("entity") == "LOC":
                word = ent.get("word", "").strip()
                if not word or len(word) < 2:
                    continue
                if word.lower() in NON_LOCATION_STOPWORDS:
                    continue
                locations.append(
                    {
                        "text": word,
                        "type": "LOCATION",
                        "start": ent.get("start"),
                        "end": ent.get("end"),
                        "ner_confidence": float(ent.get("score", 0.0)),
                    }
                )

        return locations
