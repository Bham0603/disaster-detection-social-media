import pytest
from unittest.mock import patch, MagicMock
from src.live.providers.bluesky import BlueskyProvider

@pytest.fixture
def provider():
    return BlueskyProvider({'polling': {'timeout_seconds': 5}})

@patch('src.live.providers.bluesky.requests.get')
def test_fetch_posts_success(mock_get, provider):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "posts": [
            {
                "uri": "at://did:plc:123/app.bsky.feed.post/abc",
                "author": {"handle": "user.bsky.social"},
                "record": {
                    "text": "Flood test",
                    "createdAt": "2023-10-01T12:00:00.000Z"
                }
            }
        ]
    }
    mock_get.return_value = mock_resp
    
    posts = provider.fetch_posts("flood", limit=1)
    
    assert len(posts) == 1
    assert posts[0].post_id == "at://did:plc:123/app.bsky.feed.post/abc"
    assert posts[0].author_id_or_handle == "user.bsky.social"
    assert posts[0].text == "Flood test"
    assert posts[0].post_url == "https://bsky.app/profile/user.bsky.social/post/abc"
    assert not posts[0].media_urls

@patch('src.live.providers.bluesky.requests.get')
def test_fetch_posts_error(mock_get, provider):
    mock_get.side_effect = Exception("API Error")
    posts = provider.fetch_posts("flood", limit=1)
    assert len(posts) == 0
