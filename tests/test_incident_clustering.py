import pytest
import pandas as pd
import numpy as np
from src.incident.incident_schema import PostInput, IncidentCluster
from src.incident.clustering import HybridClusterer
from src.incident.semantic_embeddings import SemanticEmbedder
from src.incident.incident_summarizer import IncidentSummarizer

@pytest.fixture
def mock_config():
    return {
        'model': {
            'embedding_model': 'all-MiniLM-L6-v2',
            'semantic_weight': 0.6,
            'location_weight': 0.2,
            'event_weight': 0.1,
            'category_weight': 0.1
        },
        'clustering': {
            'algorithm': 'hdbscan',
            'min_cluster_size': 2,
            'min_samples': 1,
            'cluster_selection_epsilon': 0.3,
            'metric': 'precomputed'
        },
        'aggregation': {
            'severity_aggregation': 'percentile_90',
            'urgency_aggregation': 'percentile_90'
        }
    }

def test_incident_schema():
    post = PostInput(id="1", text="Fire in London", processed_text="fire london", primary_location="London")
    assert post.primary_location == "London"
    assert post.severity_score == 0.0

def test_semantic_embeddings():
    embedder = SemanticEmbedder()
    emb = embedder.encode(["fire in city", "flood in town"], show_progress_bar=False)
    assert emb.shape == (2, 384)
    # Cosine distance should be > 0 between these two
    dist = 1 - np.dot(emb[0], emb[1])
    assert dist > 0

def test_hybrid_clustering(mock_config):
    df = pd.DataFrame([
        {"id": "1", "text": "fire london", "primary_location": "London", "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10},
        {"id": "2", "text": "fire london too", "primary_location": "London", "event": "E1", "humanitarian_category": "A", "severity_score": 20, "urgency_score": 20},
        {"id": "3", "text": "flood paris", "primary_location": "Paris", "event": "E2", "humanitarian_category": "B", "severity_score": 5, "urgency_score": 5}
    ])
    
    # Mock identical embeddings for 1 and 2, completely different for 3
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])
    
    clusterer = HybridClusterer(mock_config)
    dist_matrix = clusterer.build_distance_matrix(df, embeddings)
    
    assert dist_matrix[0, 1] == 0.0 # Same location, event, category, and embedding
    assert dist_matrix[0, 2] > 0.5 # Different everything

def test_incident_summarizer(mock_config):
    df = pd.DataFrame([
        {"id": "1", "text": "a", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10},
        {"id": "2", "text": "b", "primary_location": "London", "latitude": 51.6, "longitude": -0.2, "event": "E1", "humanitarian_category": "A", "severity_score": 100, "urgency_score": 100}
    ])
    labels = np.array([0, 0])
    dist_matrix = np.zeros((2, 2))
    
    summarizer = IncidentSummarizer(mock_config)
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    assert len(incidents) == 1
    assert incidents[0].primary_location == "London"
    assert incidents[0].post_count == 2
    
    # Percentile 90 of [10, 100] is 91.0
    assert incidents[0].severity == 91.0

def test_incident_summarizer_missing_confidence(mock_config):
    # This DataFrame intentionally lacks 'informativeness_confidence'
    df = pd.DataFrame([
        {"id": "1", "text": "a", "primary_location": "London", "latitude": 51.5, "longitude": -0.1, "event": "E1", "humanitarian_category": "A", "severity_score": 10, "urgency_score": 10},
        {"id": "2", "text": "b", "primary_location": "London", "latitude": 51.6, "longitude": -0.2, "event": "E1", "humanitarian_category": "A", "severity_score": 20, "urgency_score": 20}
    ])
    labels = np.array([0, 0])
    dist_matrix = np.zeros((2, 2))
    
    summarizer = IncidentSummarizer(mock_config)
    
    # Should not raise a KeyError
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    assert len(incidents) == 1
    assert incidents[0].post_count == 2

