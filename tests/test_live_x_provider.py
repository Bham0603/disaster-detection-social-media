import pytest
import os
from unittest.mock import patch, MagicMock
from src.live.providers.x_api import XProvider

@pytest.fixture
def provider():
    os.environ['X_BEARER_TOKEN'] = "test_token"
    return XProvider({'polling': {'timeout_seconds': 5}})

@patch('src.live.providers.x_api.requests.get')
def test_fetch_posts_success(mock_get, provider):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "data": [
            {
                "id": "123",
                "author_id": "456",
                "text": "Earthquake test",
                "created_at": "2023-10-01T12:00:00.000Z",
                "lang": "en"
            }
        ]
    }
    mock_get.return_value = mock_resp
    
    posts = provider.fetch_posts("earthquake", limit=1)
    
    assert len(posts) == 1
    assert posts[0].post_id == "123"
    assert posts[0].author_id_or_handle == "456"
    assert posts[0].text == "Earthquake test"
    assert posts[0].post_url == "https://twitter.com/i/web/status/123"

def test_missing_token():
    if 'X_BEARER_TOKEN' in os.environ:
        del os.environ['X_BEARER_TOKEN']
    p = XProvider({})
    assert len(p.fetch_posts("test")) == 0
