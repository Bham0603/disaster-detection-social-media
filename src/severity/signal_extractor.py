import re
import yaml
from pathlib import Path
from typing import Dict, Any

def word_to_num(word: str) -> int:
    """Simple conversion of number words to integer."""
    mapping = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
    }
    word_lower = word.lower()
    if word_lower in mapping:
        return mapping[word_lower]
    if word_lower.isdigit():
        return int(word_lower)
    return 0

class SignalExtractor:
    """Extracts explicit numeric and keyword signals from disaster texts."""
    
    def __init__(self, config_path: str = "configs/severity.yaml"):
        resolved = Path(config_path)
        if not resolved.is_file():
            resolved = Path(__file__).resolve().parents[2] / config_path
        with open(resolved, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
            
        self.keywords = self.config.get("keywords", {})
        self.regex_patterns = self.config.get("regex_patterns", {})
        
        # Compile regexes
        self.compiled_regexes = {}
        for category, patterns in self.regex_patterns.items():
            self.compiled_regexes[category] = [re.compile(p) for p in patterns]
            
    def _extract_numeric_signal(self, text: str, category: str) -> int:
        """Extracts the sum of all numeric mentions matching the category regex."""
        total = 0
        if category not in self.compiled_regexes:
            return total
            
        for pattern in self.compiled_regexes[category]:
            matches = pattern.findall(text)
            for match in matches:
                # The first group in our regex is the number/word
                num_str = match[0]
                total += word_to_num(num_str)
        return total

    def _has_keyword(self, text: str, category: str) -> bool:
        """Checks if any keyword from the category is present in the text."""
        text_lower = text.lower()
        if category not in self.keywords:
            return False
            
        for kw in self.keywords[category]:
            if kw.lower() in text_lower:
                # Basic boundary check to avoid substring matching inside other words
                # Using regex word boundary
                if re.search(r'\b' + re.escape(kw.lower()) + r'\b', text_lower):
                    return True
        return False

    def extract_signals(self, text: str, info_pred: str = "", info_conf: float = 1.0, 
                        hum_pred: str = "", hum_conf: float = 1.0) -> Dict[str, Any]:
        """
        Extracts all relevant severity and urgency signals from the text and model outputs.
        """
        signals = {
            "casualty_count": self._extract_numeric_signal(text, "casualty"),
            "injury_count": self._extract_numeric_signal(text, "injury"),
            "missing_count": self._extract_numeric_signal(text, "missing"),
            "evacuation_count": self._extract_numeric_signal(text, "evacuation"),
            
            "has_emergency_keywords": self._has_keyword(text, "emergency"),
            "has_damage_keywords": self._has_keyword(text, "damage"),
            "has_danger_keywords": self._has_keyword(text, "danger"),
            
            "informativeness_prediction": info_pred,
            "informativeness_confidence": info_conf,
            "humanitarian_prediction": hum_pred,
            "humanitarian_confidence": hum_conf
        }
        
        # Add boolean flags for counts to make rules easier
        signals["casualty_count_gt_0"] = signals["casualty_count"] > 0
        signals["injury_count_gt_0"] = signals["injury_count"] > 0
        signals["missing_count_gt_0"] = signals["missing_count"] > 0
        signals["evacuation_count_gt_0"] = signals["evacuation_count"] > 0
        
        return signals
