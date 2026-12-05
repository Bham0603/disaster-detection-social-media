"""Disaster text classification, false-positive screening, and fallback engine.

Preserves trained Transformer checkpoints (`outputs/models/transformer_best` and
`outputs/models/humanitarian_transformer_best`) or trained classical baselines
when present on disk. When trained checkpoints are unavailable, uses an
explicitly labelled rule-heuristic fallback classifier that requires
corroborating impact/event cues rather than naive keyword presence.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


DISASTER_CATEGORY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("flash_flood", re.compile(r"\bflash\s+flood(?:s|ing)?\b", re.I)),
    ("tsunami", re.compile(r"\btsunami(?:s)?\b", re.I)),
    ("volcanic_eruption", re.compile(r"\b(?:volcan(?:o|ic)|eruption|lava|ash\s+plume|pyroclastic)\b", re.I)),
    ("earthquake", re.compile(r"\b(?:earthquake|earthquakes|quake|quakes|seismic|tremor|aftershock|magnitude\s*\d)\b", re.I)),
    ("hurricane", re.compile(r"\bhurricane(?:s)?\b", re.I)),
    ("typhoon", re.compile(r"\btyphoon(?:s)?\b", re.I)),
    ("cyclone", re.compile(r"\b(?:cyclone|cyclonic|tropical\s+storm)\b", re.I)),
    ("wildfire", re.compile(r"\b(?:wildfire|wildfires|forest\s+fire|bushfire|brush\s+fire|fire\s+spreading|blaze)\b", re.I)),
    ("landslide", re.compile(r"\b(?:landslide|landslides|mudslide|mudslides|rockslide)\b", re.I)),
    ("flood", re.compile(r"\b(?:flood|floods|flooding|flooded|inundat(?:ed|ion)|waterlogging|river\s+overflow)\b", re.I)),
    ("drought", re.compile(r"\b(?:drought|severe\s+dry\s+spell|water\s+shortage|famine)\b", re.I)),
    ("extreme_weather", re.compile(r"\b(?:tornado|blizzard|hailstorm|heatwave|heat\s+wave|severe\s+storm|ice\s+storm|gale|thunderstorm)\b", re.I)),
    ("industrial_accident", re.compile(r"\b(?:chemical\s+spill|gas\s+leak|oil\s+spill|factory\s+explosion|plant\s+explosion|hazmat|derailment|toxic\s+leak)\b", re.I)),
    ("building_collapse", re.compile(r"\b(?:building\s+collapse(?:d)?|bridge\s+collapse(?:d)?|roof\s+collapse(?:d)?|structural\s+collapse)\b", re.I)),
]

# Non-disaster / metaphor / rumor screening patterns
METAPHOR_PATTERNS = [
    re.compile(r"\bflood(?:ed|ing)?\s+(?:with|my|our|the)\s+(?:emails|dms|messages|comments|requests|calls|notifications|tears|orders|memories|timeline)\b", re.I),
    re.compile(r"\bflood\s+of\s+(?:emails|comments|tears|emotions|support|applications|calls|messages|orders)\b", re.I),
    re.compile(r"\b(?:dumpster\s+fire|album\s+is\s+fire|track\s+is\s+fire|mixtape\s+is\s+fire|pure\s+fire|on\s+fire\s+tonight|friendly\s+fire|ceasefire|open\s+fire)\b", re.I),
    re.compile(r"\b(?:political|economic|market|tech|cultural)\s+earthquake\b", re.I),
    re.compile(r"\b(?:disaster\s+(?:movie|film|class|masterclass|artist)|box\s+office\s+disaster|fashion\s+disaster)\b", re.I),
]

FALSE_ALARM_PATTERNS = [
    re.compile(r"\b(?:false\s+alarm|hoax|not\s+an\s+earthquake|no\s+tsunami\s+threat|test\s+alert|this\s+is\s+(?:only\s+)?a\s+test|alert\s+cancelled|misreported)\b", re.I),
]

PREPAREDNESS_PATTERNS = [
    re.compile(r"\b(?:preparedness|earthquake\s+drill|fire\s+drill|tsunami\s+drill|evacuation\s+drill|safety\s+tips|emergency\s+kit|go\s+bag|how\s+to\s+prepare|disaster\s+insurance|tabletop\s+exercise|shakeout)\b", re.I),
]

HISTORICAL_PATTERNS = [
    re.compile(r"\b(?:\d+\s+years\s+ago|decades\s+ago|anniversary\s+of|on\s+this\s+day\s+in|remembering\s+the\s+(?:19\d\d|20[01]\d)|back\s+in\s+(?:19\d\d|20[01]\d)|memorial\s+for)\b", re.I),
]

GENERAL_NEWS_META_PATTERNS = [
    re.compile(r"\b(?:by\s+20[3-9]\d|budget\s+bill|policy\s+debate|parliament\s+debates|documentary|research\s+paper|study\s+finds|insurance\s+premium)\b", re.I),
]

# Corroborating situational/impact cues required so bare hazard words do not trigger alerts
IMPACT_CUE_PATTERN = re.compile(
    r"\b(?:"
    r"hit|hits|struck|strikes|damaged|destroyed|collapsed|washed\s+away|submerged|inundated|"
    r"evacuate|evacuated|evacuation|evacuations|trapped|stranded|rescued|rescue|missing|displaced|"
    r"dead|killed|fatalities|deaths|injured|hurt|wounded|hospitalized|casualties|"
    r"warning|advisory|alert|emergency|urgent|help|magnitude|aftershock|epicenter|landfall|"
    r"spreading|erupted|overflowed|overflowing|blocked|power\s+outage|blackout|"
    r"major|severe|massive|heavy|intense|breaking|shelter|relief|victims|"
    r"houses|homes|buildings|roads|bridges|highway|town|city|village|coast|coastal|today|now"
    r")\b",
    re.I,
)

HUMANITARIAN_RULES: List[Tuple[str, re.Pattern[str]]] = [
    ("injured_or_dead_people", re.compile(r"\b(?:dead|killed|fatalities|deaths|casualties|injured|hurt|wounded|hospitalized)\b", re.I)),
    ("missing_and_found_people", re.compile(r"\b(?:missing|unaccounted\s+for|lost\s+contact|found\s+alive)\b", re.I)),
    ("displaced_and_evacuations", re.compile(r"\b(?:evacuate|evacuated|evacuation|displaced|fleeing|shelter(?:s|ed)?|homeless)\b", re.I)),
    ("requests_or_needs", re.compile(r"\b(?:need\s+(?:help|rescue|water|food|medical)|trapped|send\s+help|urgent\s+need|sos)\b", re.I)),
    ("infrastructure_and_utilities_damage", re.compile(r"\b(?:collapsed|destroyed|damaged|washed\s+away|blocked|bridge|road|highway|power\s+outage|houses|buildings)\b", re.I)),
    ("response_efforts", re.compile(r"\b(?:rescue|firefighters|first\s+responders|coast\s+guard|military|relief\s+team|inspection)\b", re.I)),
    ("caution_and_advice", re.compile(r"\b(?:warning|advisory|alert|avoid|stay\s+indoors|seek\s+shelter|precaution)\b", re.I)),
    ("donation_and_volunteering", re.compile(r"\b(?:donate|donation|volunteer|fundraiser|relief\s+fund)\b", re.I)),
    ("sympathy_and_support", re.compile(r"\b(?:prayers|thoughts\s+and\s+prayers|condolences|stay\s+strong)\b", re.I)),
    ("affected_individual", re.compile(r"\b(?:residents|victims|families|villagers|commuters|affected)\b", re.I)),
]


@dataclass
class ClassificationResult:
    informativeness: str
    info_conf: float
    humanitarian: str
    hum_conf: float
    disaster_type: str
    report_category: str
    model_backend: str
    evidence_keywords: List[str]


class DisasterNLPClassifier:
    """Layered disaster classifier supporting Transformer checkpoints + safe fallback."""

    def __init__(self, device: Any = None):
        self.device = device
        self.model_backend = "rule_heuristic_fallback"

        self.info_tokenizer = None
        self.info_model = None
        self.info_id2label: Dict[int, str] = {}

        self.hum_tokenizer = None
        self.hum_model = None
        self.hum_id2label: Dict[int, str] = {}

        self.baseline_vectorizer = None
        self.baseline_model = None

        self._load_available_models()

    @staticmethod
    def _has_hf_checkpoint(model_dir: Path) -> bool:
        return model_dir.is_dir() and (model_dir / "config.json").is_file()

    def _load_available_models(self) -> None:
        info_dir = PROJECT_ROOT / "outputs" / "models" / "transformer_best"
        hum_dir = PROJECT_ROOT / "outputs" / "models" / "humanitarian_transformer_best"

        if self._has_hf_checkpoint(info_dir) and self._has_hf_checkpoint(hum_dir):
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                if self.device is None:
                    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                self.info_tokenizer = AutoTokenizer.from_pretrained(str(info_dir), local_files_only=True)
                self.info_model = AutoModelForSequenceClassification.from_pretrained(
                    str(info_dir), local_files_only=True
                ).to(self.device)
                self.info_model.eval()
                self.info_id2label = {int(k): v for k, v in self.info_model.config.id2label.items()}

                self.hum_tokenizer = AutoTokenizer.from_pretrained(str(hum_dir), local_files_only=True)
                self.hum_model = AutoModelForSequenceClassification.from_pretrained(
                    str(hum_dir), local_files_only=True
                ).to(self.device)
                self.hum_model.eval()
                self.hum_id2label = {int(k): v for k, v in self.hum_model.config.id2label.items()}

                self.model_backend = "distilbert_transformer"
                logger.info("Loaded trained transformer models from outputs/models/.")
                return
            except Exception as exc:
                logger.warning(
                    "Failed loading transformer checkpoints (%s); checking classical baseline.",
                    exc,
                )

        vec_path = PROJECT_ROOT / "outputs" / "models" / "tfidf_vectorizer.joblib"
        lr_path = PROJECT_ROOT / "outputs" / "models" / "logistic_regression.joblib"
        if vec_path.is_file() and lr_path.is_file():
            try:
                import joblib

                self.baseline_vectorizer = joblib.load(vec_path)
                self.baseline_model = joblib.load(lr_path)
                self.model_backend = "classical_tfidf_lr"
                logger.info("Loaded trained classical TF-IDF + LogisticRegression baseline.")
                return
            except Exception as exc:
                logger.warning("Failed loading classical baseline (%s).", exc)

        self.model_backend = "rule_heuristic_fallback"
        logger.info(
            "No trained checkpoints found in outputs/models/; using explicitly labelled rule_heuristic_fallback."
        )

    def _predict_transformer(self, text: str, tokenizer: Any, model: Any, id2label: Dict[int, str]) -> Tuple[str, float]:
        import torch

        encoded = tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=128
        ).to(self.device)
        with torch.no_grad():
            outputs = model(**encoded)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
        return id2label[pred.item()], float(conf.item())

    @staticmethod
    def infer_disaster_type(text: str) -> str:
        for dtype, pattern in DISASTER_CATEGORY_PATTERNS:
            if pattern.search(text):
                return dtype
        return "other"

    @staticmethod
    def detect_report_category(text: str) -> str:
        for pat in METAPHOR_PATTERNS:
            if pat.search(text):
                return "irrelevant"
        for pat in FALSE_ALARM_PATTERNS:
            if pat.search(text):
                return "false_alarm"
        for pat in PREPAREDNESS_PATTERNS:
            if pat.search(text):
                return "disaster_preparedness"
        for pat in HISTORICAL_PATTERNS:
            if pat.search(text):
                return "historical_discussion"
        for pat in GENERAL_NEWS_META_PATTERNS:
            if pat.search(text):
                return "general_news"

        has_disaster_term = any(pat.search(text) for _, pat in DISASTER_CATEGORY_PATTERNS)
        has_impact_cue = bool(IMPACT_CUE_PATTERN.search(text))

        if has_disaster_term and has_impact_cue:
            return "actual_disaster_report"
        if has_disaster_term:
            # Bare hazard term without corroborating situational/impact cues
            return "general_news"
        return "irrelevant"

    @staticmethod
    def _infer_humanitarian_fallback(text: str) -> Tuple[str, float]:
        for label, pat in HUMANITARIAN_RULES:
            if pat.search(text):
                return label, 0.72
        return "not_humanitarian", 0.55

    @staticmethod
    def extract_evidence_keywords(text: str) -> List[str]:
        terms: List[str] = []
        for _, pat in DISASTER_CATEGORY_PATTERNS:
            for m in pat.findall(text):
                val = m.strip().lower()
                if val and val not in terms:
                    terms.append(val)
        for m in IMPACT_CUE_PATTERN.findall(text):
            val = m.strip().lower()
            if val and val not in terms:
                terms.append(val)
        return terms[:10]

    def classify(
        self,
        raw_text: str,
        cleaned_text: str,
        is_official_source: bool = False,
        override_disaster_type: Optional[str] = None,
        override_humanitarian: Optional[str] = None,
        override_confidence: Optional[float] = None,
    ) -> ClassificationResult:
        text_for_rules = raw_text or cleaned_text
        evidence = self.extract_evidence_keywords(text_for_rules)
        disaster_type = override_disaster_type or self.infer_disaster_type(text_for_rules)

        if is_official_source:
            hum_cat = override_humanitarian or self._infer_humanitarian_fallback(text_for_rules)[0]
            return ClassificationResult(
                informativeness="informative",
                info_conf=float(override_confidence if override_confidence is not None else 0.96),
                humanitarian=hum_cat,
                hum_conf=0.90,
                disaster_type=disaster_type,
                report_category="actual_disaster_report",
                model_backend="official_feed_adapter",
                evidence_keywords=evidence,
            )

        report_cat = self.detect_report_category(text_for_rules)

        # False-positive screening overrides naive keyword matches
        if report_cat in {"irrelevant", "false_alarm", "disaster_preparedness", "historical_discussion"}:
            return ClassificationResult(
                informativeness="not_informative",
                info_conf=0.88,
                humanitarian="not_humanitarian",
                hum_conf=0.85,
                disaster_type=disaster_type,
                report_category=report_cat,
                model_backend=self.model_backend,
                evidence_keywords=evidence,
            )

        if self.model_backend == "distilbert_transformer":
            info_pred, info_conf = self._predict_transformer(
                cleaned_text, self.info_tokenizer, self.info_model, self.info_id2label
            )
            if report_cat == "general_news" and not IMPACT_CUE_PATTERN.search(text_for_rules):
                info_pred = "not_informative"
                info_conf = min(info_conf, 0.45)

            hum_pred, hum_conf = self._predict_transformer(
                cleaned_text, self.hum_tokenizer, self.hum_model, self.hum_id2label
            )
            return ClassificationResult(
                informativeness=info_pred,
                info_conf=info_conf,
                humanitarian=hum_pred,
                hum_conf=hum_conf,
                disaster_type=disaster_type,
                report_category=report_cat,
                model_backend=self.model_backend,
                evidence_keywords=evidence,
            )

        if self.model_backend == "classical_tfidf_lr":
            vec = self.baseline_vectorizer.transform([cleaned_text])
            probs = self.baseline_model.predict_proba(vec)[0]
            pred_idx = int(probs.argmax())
            info_pred = "informative" if pred_idx == 1 else "not_informative"
            info_conf = float(probs[pred_idx])
            if report_cat == "general_news" and not IMPACT_CUE_PATTERN.search(text_for_rules):
                info_pred = "not_informative"
                info_conf = min(info_conf, 0.45)
            hum_pred, hum_conf = self._infer_humanitarian_fallback(text_for_rules)
            return ClassificationResult(
                informativeness=info_pred,
                info_conf=info_conf,
                humanitarian=hum_pred,
                hum_conf=hum_conf,
                disaster_type=disaster_type,
                report_category=report_cat,
                model_backend=self.model_backend,
                evidence_keywords=evidence,
            )

        # Explicitly labelled rule-heuristic fallback
        if report_cat == "actual_disaster_report":
            # Confidence scales gently with evidence count, capped at 0.85 to remain honest
            conf = min(0.85, 0.58 + 0.05 * len(evidence))
            hum_pred, hum_conf = self._infer_humanitarian_fallback(text_for_rules)
            return ClassificationResult(
                informativeness="informative",
                info_conf=round(conf, 3),
                humanitarian=hum_pred,
                hum_conf=hum_conf,
                disaster_type=disaster_type,
                report_category="actual_disaster_report",
                model_backend="rule_heuristic_fallback",
                evidence_keywords=evidence,
            )

        return ClassificationResult(
            informativeness="not_informative",
            info_conf=0.65,
            humanitarian="not_humanitarian",
            hum_conf=0.70,
            disaster_type=disaster_type,
            report_category=report_cat,
            model_backend="rule_heuristic_fallback",
            evidence_keywords=evidence,
        )
