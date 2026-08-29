from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class PostInput:
    """
    Unified input schema for an individual social media post from Phase 5-10.
    """
    id: str
    text: str
    processed_text: str
    event: Optional[str] = None
    
    # Text predictions
    informativeness_prediction: str = "not_informative"
    informativeness_confidence: float = 1.0
    humanitarian_category: str = "not_humanitarian"
    severity_score: float = 0.0
    urgency_score: float = 0.0
    
    # Location features
    extracted_locations: List[str] = field(default_factory=list)
    primary_location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None

@dataclass
class IncidentCluster:
    """
    Output schema for a clustered incident.
    """
    incident_id: int
    representative_text: str
    post_ids: List[str]
    post_count: int
    
    # Spatial info
    locations: List[str] = field(default_factory=list)
    locations_ranked: dict = field(default_factory=dict)
    primary_location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    
    # Categorization
    disaster_event: Optional[str] = None
    humanitarian_categories: List[str] = field(default_factory=list)
    
    # Aggregated metrics
    severity: float = 0.0
    severity_level: str = "low"
    urgency: float = 0.0
    urgency_level: str = "normal"
    confidence: float = 0.0
