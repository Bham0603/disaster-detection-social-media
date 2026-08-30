import time
import logging
from typing import Dict, Any, List
from datetime import datetime, timezone

from src.live.schema import NormalizedPost
from src.live.database import LiveDatabase
from src.live.deduplication import Deduplicator
from src.live.live_processor import LiveProcessor
from src.live.incident_assignment import IncidentAssigner
from src.live.providers.bluesky import BlueskyProvider
from src.live.providers.x_api import XProvider

logger = logging.getLogger(__name__)

class LivePoller:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize DB
        db_path = config.get('storage', {}).get('database_path', 'data/live/incidents.db')
        self.db = LiveDatabase(db_path)
        
        # Core components
        self.dedup = Deduplicator(self.db)
        self.processor = LiveProcessor(config)
        self.assigner = IncidentAssigner(self.db, config)
        
        # Provider
        provider_name = config.get('provider', {}).get('default', 'bluesky')
        if provider_name == 'bluesky':
            self.provider = BlueskyProvider(config)
        elif provider_name == 'x':
            self.provider = XProvider(config)
        else:
            raise ValueError(f"Unknown provider: {provider_name}")
            
        is_healthy, msg = self.provider.health_check()
        if not is_healthy:
            logger.warning(f"Provider health check failed: {msg}")
        else:
            logger.info(f"Provider {provider_name} is healthy.")

    def run_cycle(self) -> Dict[str, int]:
        queries = self.config.get('queries', {}).get('disaster_keywords', [])
        limit = self.config.get('polling', {}).get('batch_size', 20)
        
        metrics = {
            'fetched': 0,
            'duplicates': 0,
            'processed': 0,
            'incidents_updated': 0,
            'incidents_created': 0,
            'errors': 0
        }
        
        for q in queries:
            try:
                posts = self.provider.fetch_posts(q, limit=limit)
                metrics['fetched'] += len(posts)
                
                for post in posts:
                    if self.dedup.is_duplicate(post.post_id, post.text):
                        metrics['duplicates'] += 1
                        continue
                        
                    # Save to DB first
                    if not self.db.insert_post(post.model_dump()):
                        metrics['duplicates'] += 1
                        continue
                        
                    # Process via AI
                    try:
                        ai_result = self.processor.process_post(post)
                        if not ai_result:
                            # Not informative or failed
                            continue
                            
                        metrics['processed'] += 1
                        
                        # Assign to Incident
                        inc_id, action = self.assigner.assign(ai_result, post.created_at)
                        
                        if action == "CREATED":
                            metrics['incidents_created'] += 1
                        elif action == "UPDATED":
                            metrics['incidents_updated'] += 1
                            
                    except Exception as e:
                        logger.error(f"Error processing post {post.post_id}: {e}")
                        metrics['errors'] += 1
                        
            except Exception as e:
                logger.error(f"Error fetching from provider for query '{q}': {e}")
                metrics['errors'] += 1
                
        # Handle time windows for active incidents (cleanup)
        self._update_incident_status()
        
        return metrics
        
    def _update_incident_status(self):
        active = self.db.get_active_incidents()
        now = datetime.now(timezone.utc)
        active_hours = self.config.get('processing', {}).get('time_windows', {}).get('active_timeout_hours', 24)
        closed_days = self.config.get('processing', {}).get('time_windows', {}).get('closed_timeout_days', 7)
        
        for inc in active:
            last_activity = datetime.fromisoformat(inc['last_activity_at'].replace('Z', '+00:00'))
            if last_activity.tzinfo is None:
                last_activity = last_activity.replace(tzinfo=timezone.utc)
            hours_diff = (now - last_activity).total_seconds() / 3600.0
            
            if hours_diff > (closed_days * 24):
                inc['status'] = 'CLOSED'
                self.db.update_incident(inc)
            elif hours_diff > active_hours:
                inc['status'] = 'QUIET'
                self.db.update_incident(inc)

    def run_continuous(self):
        interval = self.config.get('polling', {}).get('interval_seconds', 60)
        logger.info(f"Starting continuous polling every {interval}s")
        
        try:
            while True:
                logger.info("Starting polling cycle...")
                start_time = time.time()
                
                metrics = self.run_cycle()
                
                elapsed = time.time() - start_time
                logger.info(f"Cycle completed in {elapsed:.2f}s. Metrics: {metrics}")
                
                sleep_time = max(0, interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
        except KeyboardInterrupt:
            logger.info("Stopping continuous poller.")
