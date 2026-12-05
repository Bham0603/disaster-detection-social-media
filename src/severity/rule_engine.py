from pathlib import Path
import yaml
from typing import Dict, Any, Tuple

class SeverityEngine:
    """Calculates a deterministic severity score and level based on extracted signals."""
    
    def __init__(self, config_path: str = "configs/severity.yaml"):
        resolved = Path(config_path)
        if not resolved.is_file():
            resolved = Path(__file__).resolve().parents[2] / config_path
        with open(resolved, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)["severity"]
            
    def get_level(self, score: float) -> str:
        for level, (low, high) in self.config["levels"].items():
            if low <= score <= high:
                return level
        return "high" if score > 100 else "low"

    def calculate_severity(self, signals: Dict[str, Any]) -> Tuple[float, str, list]:
        """
        Returns (score, level, explanation_list).
        """
        explanation = []
        score = 0.0
        
        # Base score from humanitarian prediction
        hum_pred = signals.get("humanitarian_prediction", "not_humanitarian")
        base_score = self.config["base_scores"].get(hum_pred, 5)
        score += base_score
        explanation.append(f"Base score from humanitarian class '{hum_pred}': {base_score}")
        
        # Apply confidence multiplier to base score
        hum_conf = signals.get("humanitarian_confidence", 1.0)
        conf_cfg = self.config["confidence_multiplier"]
        if hum_conf >= conf_cfg["high_threshold"]:
            score *= conf_cfg["high_boost"]
            explanation.append(f"High confidence ({hum_conf:.2f}) boosted base score by {conf_cfg['high_boost']}x")
        elif hum_conf <= conf_cfg["low_threshold"]:
            score *= conf_cfg["low_penalty"]
            explanation.append(f"Low confidence ({hum_conf:.2f}) penalized base score by {conf_cfg['low_penalty']}x")
            
        # Additive signal boosts
        for signal_name, boost_val in self.config["signal_boosts"].items():
            if signals.get(signal_name, False):
                score += boost_val
                explanation.append(f"Signal '{signal_name}' found: +{boost_val}")
                
        # Cap score if not informative
        info_pred = signals.get("informativeness_prediction", "informative")
        if info_pred == "not_informative":
            cap = self.config["not_informative_cap"]
            if score > cap:
                score = cap
                explanation.append(f"Capped at {cap} because post is 'not_informative'")
                
        # Hard cap at 100
        if score > 100:
            score = 100.0
            explanation.append("Score capped at maximum 100")
            
        # Round score
        score = round(score, 1)
        level = self.get_level(score)
        
        return score, level, explanation
