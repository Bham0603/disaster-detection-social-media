from pathlib import Path
import yaml
from typing import Dict, Any, Tuple

class UrgencyEngine:
    """Calculates a deterministic urgency score and level based on extracted signals."""
    
    def __init__(self, config_path: str = "configs/severity.yaml"):
        resolved = Path(config_path)
        if not resolved.is_file():
            resolved = Path(__file__).resolve().parents[2] / config_path
        with open(resolved, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)["urgency"]
            
    def get_level(self, score: float) -> str:
        for level, (low, high) in self.config["levels"].items():
            if low <= score <= high:
                return level
        return "emergency" if score > 100 else "normal"

    def calculate_urgency(self, signals: Dict[str, Any]) -> Tuple[float, str, list]:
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
        
        # Note: Urgency doesn't penalize for low confidence in the same way, 
        # because high urgency might need human review even if confidence is low.
        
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
