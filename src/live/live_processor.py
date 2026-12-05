from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

# Ensure pyarrow/pandas DLLs initialize before torch on Windows to avoid
# access violations when transformers/sklearn subsequently import pyarrow.
try:
    import pyarrow  # noqa: F401
    import pandas  # noqa: F401
except Exception:
    pass

import numpy as np
import torch

from src.live.classifier import DisasterNLPClassifier
from src.live.schema import NormalizedPost
from src.location.geocoder import OfflineGeocoder, validate_coordinates
from src.location.location_normalizer import LocationNormalizer
from src.location.ner_extractor import LocationNER
from src.preprocessing.text_cleaner import PreprocessingConfig, preprocess_text
from src.severity.rule_engine import SeverityEngine
from src.severity.signal_extractor import SignalExtractor
from src.severity.urgency_engine import UrgencyEngine

logger = logging.getLogger(__name__)


def _fallback_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic L2-normalized hashed n-gram embedding fallback."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


_EMBEDDING_MODEL_CACHE: Dict[str, Any] = {}


class LiveProcessor:
    """End-to-end NLP, severity/urgency, and global geolocation processor."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("[LiveProcessor] Initializing on %s...", self.device)

        self.text_config = PreprocessingConfig()
        self.classifier = DisasterNLPClassifier(device=self.device)
        self.model_backend = self.classifier.model_backend

        # Sentence embedding model with process-level cache & offline-safe fallback
        cache_key = str(self.device)
        self.embedding_model = _EMBEDDING_MODEL_CACHE.get(cache_key)
        if self.embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                try:
                    self.embedding_model = SentenceTransformer(
                        "all-MiniLM-L6-v2", device=cache_key, local_files_only=True
                    )
                except Exception:
                    self.embedding_model = SentenceTransformer(
                        "all-MiniLM-L6-v2", device=cache_key
                    )
                _EMBEDDING_MODEL_CACHE[cache_key] = self.embedding_model
            except Exception as exc:
                logger.warning(
                    "SentenceTransformer 'all-MiniLM-L6-v2' unavailable (%s); using hashed embedding fallback.",
                    exc,
                )

        # Severity, urgency, and global geolocation components
        self.signal_extractor = SignalExtractor()
        self.severity_engine = SeverityEngine()
        self.urgency_engine = UrgencyEngine()

        self.ner = LocationNER(model_name="dslim/bert-base-NER")
        self.normalizer = LocationNormalizer()
        self.geocoder = OfflineGeocoder()

    def _encode_embedding(self, text: str) -> np.ndarray:
        if self.embedding_model is not None:
            try:
                emb = self.embedding_model.encode(text, normalize_embeddings=True)
                return np.asarray(emb, dtype=np.float32)
            except Exception as exc:
                logger.warning("Embedding encode failed (%s); using fallback vector.", exc)
        return _fallback_embedding(text)

    def _resolve_social_locations(self, raw_text: str) -> Dict[str, Any]:
        raw_locs = self.ner.extract_locations(raw_text)
        norm_locs = self.normalizer.normalize_locations(raw_locs)

        primary_loc = None
        city = None
        lat: Optional[float] = None
        lon: Optional[float] = None
        country: Optional[str] = None
        region: Optional[str] = None
        geocoding_status = "unresolved"
        loc_conf = 0.0
        locations_ranked: List[Dict[str, Any]] = []

        context_names = [loc["location_normalized"] for loc in norm_locs]

        if norm_locs:
            for loc in norm_locs:
                geo = self.geocoder.geocode(
                    loc["location_normalized"], context_locations=context_names
                )
                valid_lat, valid_lon = validate_coordinates(
                    geo.get("latitude"), geo.get("longitude")
                )
                locations_ranked.append(
                    {
                        "location_text": loc["text"],
                        "location_normalized": loc["location_normalized"],
                        "confidence": loc.get("ner_confidence", loc.get("score", 0.0)),
                        "city": geo.get("city"),
                        "country": geo.get("country"),
                        "region": geo.get("state"),
                        "latitude": valid_lat,
                        "longitude": valid_lon,
                        "geocoding_status": geo.get("geocoding_status", "unresolved"),
                    }
                )

            # Prefer a city-resolved entry (with valid coordinates) over country-only entries
            best_loc = next(
                (item for item in locations_ranked if item.get("geocoding_status") == "resolved_city"),
                None,
            )
            if best_loc is None:
                best_loc = next(
                    (
                        item
                        for item in locations_ranked
                        if item.get("geocoding_status") in {"resolved_country", "resolved_region"}
                    ),
                    locations_ranked[0],
                )

            if best_loc.get("geocoding_status") in {"resolved_city", "resolved_country", "resolved_region"}:
                primary_loc = best_loc["location_normalized"]
                city = best_loc.get("city") or (
                    best_loc["location_normalized"].title()
                    if best_loc.get("geocoding_status") == "resolved_city"
                    else None
                )
                lat = best_loc["latitude"]
                lon = best_loc["longitude"]
                country = best_loc["country"]
                region = best_loc["region"]
                geocoding_status = best_loc["geocoding_status"]
                loc_conf = float(best_loc["confidence"] or 0.0)

        return {
            "primary_location": primary_loc,
            "city": city,
            "latitude": lat,
            "longitude": lon,
            "country": country,
            "region": region,
            "geocoding_status": geocoding_status,
            "location_confidence": loc_conf,
            "locations_ranked": locations_ranked,
        }

    def _resolve_official_location(self, post: NormalizedPost) -> Dict[str, Any]:
        meta = post.provider_metadata or {}
        lat, lon = validate_coordinates(meta.get("latitude"), meta.get("longitude"))
        place = meta.get("place") or meta.get("country_raw") or ""
        country = self.geocoder.normalize_country(meta.get("country_raw") or meta.get("iso3"))
        region = None
        city = None
        primary_loc = place.strip() or country or None
        geocoding_status = "unresolved"

        if lat is not None and lon is not None:
            rev = self.geocoder.reverse_lookup(lat, lon)
            city = rev.get("city")
            region = rev.get("region")
            if not country or country == "Southern East Pacific Rise":
                country = rev.get("country") or country
            if place:
                geo_place = self.geocoder.geocode(place)
                if geo_place.get("country") and (not country or country == "International Waters / Offshore"):
                    country = geo_place["country"]
                city = city or geo_place.get("city")
            primary_loc = primary_loc or city or country or f"{lat:.2f}, {lon:.2f}"
            geocoding_status = "resolved_coords"
        elif place:
            geo = self.geocoder.geocode(place)
            lat, lon = validate_coordinates(geo.get("latitude"), geo.get("longitude"))
            country = country or geo.get("country")
            region = geo.get("state")
            city = geo.get("city")
            geocoding_status = geo.get("geocoding_status", "unresolved")

        locations_ranked = []
        if primary_loc:
            locations_ranked.append(
                {
                    "location_text": primary_loc,
                    "location_normalized": primary_loc.lower(),
                    "confidence": 0.98 if lat is not None else 0.8,
                    "city": city,
                    "country": country,
                    "region": region,
                    "latitude": lat,
                    "longitude": lon,
                    "geocoding_status": geocoding_status,
                }
            )

        return {
            "primary_location": primary_loc,
            "city": city,
            "latitude": lat,
            "longitude": lon,
            "country": country,
            "region": region,
            "geocoding_status": geocoding_status,
            "location_confidence": 0.98 if lat is not None else (0.75 if country else 0.0),
            "locations_ranked": locations_ranked,
        }

    def process_post(self, post: NormalizedPost) -> Optional[Dict[str, Any]]:
        cleaned_text = preprocess_text(post.text, self.text_config)
        if not cleaned_text:
            return None

        meta = post.provider_metadata or {}
        is_official = bool(post.is_official_source)

        clf = self.classifier.classify(
            raw_text=post.text,
            cleaned_text=cleaned_text,
            is_official_source=is_official,
            override_disaster_type=meta.get("disaster_type"),
            override_humanitarian=meta.get("humanitarian_category"),
            override_confidence=meta.get("confidence"),
        )

        min_conf = float(self.config.get("filters", {}).get("minimum_confidence", 0.50))
        if not is_official and (clf.informativeness == "not_informative" or clf.info_conf < min_conf):
            return None

        if is_official and meta.get("severity_score") is not None:
            sev_score = float(meta["severity_score"])
            sev_lvl = str(meta.get("severity_level") or self.severity_engine.get_level(sev_score)).lower()
            urg_score = float(meta.get("urgency_score", sev_score))
            urg_lvl = str(meta.get("urgency_level") or self.urgency_engine.get_level(urg_score)).lower()
        else:
            signals = self.signal_extractor.extract_signals(
                cleaned_text,
                clf.informativeness,
                clf.info_conf,
                clf.humanitarian,
                clf.hum_conf,
            )
            sev_score, sev_lvl, _ = self.severity_engine.calculate_severity(signals)
            urg_score, urg_lvl, _ = self.urgency_engine.calculate_urgency(signals)

        loc_info = (
            self._resolve_official_location(post)
            if is_official
            else self._resolve_social_locations(post.text)
        )

        embedding = self._encode_embedding(cleaned_text)
        title = meta.get("title")
        if not title:
            snippet = (post.text or cleaned_text).strip().replace("\n", " ")
            title = snippet[:117] + "..." if len(snippet) > 120 else snippet

        return {
            "post_id": post.post_id,
            "external_post_id": post.external_post_id or post.post_id,
            "source": post.source,
            "source_url": post.post_url,
            "author": post.author_id_or_handle,
            "external_event_id": meta.get("external_event_id"),
            "verification_status": post.verification_status or (
                "official_verified" if is_official else "unverified_social"
            ),
            "title": title,
            "processed_text": cleaned_text,
            "raw_text": post.text,
            "informativeness": clf.informativeness,
            "info_conf": clf.info_conf,
            "humanitarian": clf.humanitarian,
            "hum_conf": clf.hum_conf,
            "disaster_type": clf.disaster_type,
            "report_category": clf.report_category,
            "model_backend": clf.model_backend,
            "evidence_keywords": clf.evidence_keywords,
            "severity_score": sev_score,
            "severity_level": sev_lvl.lower(),
            "urgency_score": urg_score,
            "urgency_level": urg_lvl.lower(),
            **loc_info,
            "embedding": embedding.tobytes(),
        }
