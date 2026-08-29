import os
import time
import json
import yaml
import logging
from datetime import datetime
from src.live.poller import LivePoller
from src.live.schema import NormalizedPost

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def generate_demo_posts():
    """Generate dummy demo posts if no real fixture exists."""
    now = datetime.utcnow()
    posts = [
        {
            "post_id": "demo_1", "source": "demo", "author_id_or_handle": "user1",
            "text": "Huge flooding in downtown Mumbai right now. Roads are completely blocked.",
            "created_at": now.isoformat(), "language": "en"
        },
        {
            "post_id": "demo_2", "source": "demo", "author_id_or_handle": "user2",
            "text": "People are trapped in their houses in Mumbai due to the severe flood. Send help!",
            "created_at": now.isoformat(), "language": "en"
        },
        {
            "post_id": "demo_3", "source": "demo", "author_id_or_handle": "user3",
            "text": "Just felt a massive earthquake in Tokyo. Buildings shaking.",
            "created_at": now.isoformat(), "language": "en"
        },
        {
            "post_id": "demo_4", "source": "demo", "author_id_or_handle": "user4",
            "text": "Earthquake damage reported in Kathmandu. Many buildings have collapsed.",
            "created_at": now.isoformat(), "language": "en"
        }
    ]
    return [NormalizedPost(**p) for p in posts]

def run_demo():
    with open('configs/live_ingestion.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    poller = LivePoller(config)
    posts = generate_demo_posts()
    
    logging.info(f"Injecting {len(posts)} demo posts into live pipeline...")
    
    metrics = {
        'fetched': len(posts), 'duplicates': 0, 'processed': 0, 
        'incidents_updated': 0, 'incidents_created': 0, 'errors': 0
    }
    
    for post in posts:
        if poller.dedup.is_duplicate(post.post_id, post.text):
            metrics['duplicates'] += 1
            continue
            
        if not poller.db.insert_post(post.model_dump()):
            metrics['duplicates'] += 1
            continue
            
        try:
            ai_result = poller.processor.process_post(post)
            if ai_result:
                metrics['processed'] += 1
                inc_id, action = poller.assigner.assign(ai_result, post.created_at)
                if action == "CREATED": metrics['incidents_created'] += 1
                elif action == "UPDATED": metrics['incidents_updated'] += 1
        except Exception as e:
            logging.error(f"Error processing post {post.post_id}: {e}")
            metrics['errors'] += 1
            
        time.sleep(1) # simulate arrival time
        
    logging.info(f"Demo complete. Metrics: {metrics}")

if __name__ == "__main__":
    run_demo()
