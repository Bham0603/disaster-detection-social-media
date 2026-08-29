import argparse
import json
import yaml
import logging
from src.live.poller import LivePoller
from src.live.schema import NormalizedPost

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def replay(jsonl_file: str):
    with open('configs/live_ingestion.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    poller = LivePoller(config)
    
    with open(jsonl_file, 'r') as f:
        posts = [NormalizedPost(**json.loads(line)) for line in f]
        
    logging.info(f"Replaying {len(posts)} posts from {jsonl_file}...")
    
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
            
    logging.info(f"Replay complete. Metrics: {metrics}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help="Path to JSONL file containing normalized posts")
    args = parser.parse_args()
    replay(args.file)
