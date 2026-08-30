import pytest
from datetime import datetime
from unittest.mock import MagicMock, patch
from src.live.poller import LivePoller

@pytest.fixture
def mock_config():
    return {
        'provider': {'default': 'bluesky'},
        'queries': {'disaster_keywords': ['flood']},
        'polling': {'batch_size': 2},
        'storage': {'database_path': ':memory:'} # in-memory for tests
    }

@patch('src.live.poller.LiveProcessor')
@patch('src.live.poller.BlueskyProvider')
def test_poller_run_cycle(mock_provider_class, mock_processor_class, mock_config):
    # Mock Provider
    mock_provider = mock_provider_class.return_value
    mock_provider.health_check.return_value = (True, "OK")
    
    # Mock post
    mock_post = MagicMock()
    mock_post.post_id = "1"
    mock_post.text = "test"
    mock_post.model_dump.return_value = {
        'post_id': '1', 'source': 'b', 'author_id_or_handle': 'a',
        'text': 'test', 'created_at': '2023-10-01T12:00:00',
        'language': 'en', 'post_url': '', 'media_urls': [], 
        'is_repost': False, 'raw_payload_reference': {}
    }
    mock_post.created_at = datetime.fromisoformat("2023-10-01T12:00:00+00:00")
    
    mock_provider.fetch_posts.return_value = [mock_post]
    
    # Mock Processor
    mock_processor = mock_processor_class.return_value
    mock_processor.process_post.return_value = {
        'post_id': '1', 'processed_text': 'test', 'primary_location': None,
        'severity_level': 'LOW', 'urgency_level': 'NORMAL', 'info_conf': 0.9,
        'humanitarian': 'not_humanitarian', 'embedding': b'123'
    }
    
    poller = LivePoller(mock_config)
    
    # Mock Assigner (skip actual DB)
    poller.assigner = MagicMock()
    poller.assigner.assign.return_value = ("inc_1", "CREATED")
    
    metrics = poller.run_cycle()
    
    assert metrics['fetched'] == 1
    assert metrics['processed'] == 1
    assert metrics['incidents_created'] == 1
    assert metrics['duplicates'] == 0
    
    # Run again -> should be duplicate
    metrics2 = poller.run_cycle()
    assert metrics2['duplicates'] == 1
    assert metrics2['processed'] == 0
