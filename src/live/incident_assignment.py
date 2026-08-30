import uuid
import numpy as np
from datetime import datetime
from typing import Dict, Any

class IncidentAssigner:
    def __init__(self, db, config: Dict[str, Any]):
        self.db = db
        self.similarity_threshold = config.get('processing', {}).get('similarity_threshold', 0.65)
        
    def _cosine_similarity(self, v1, v2):
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    def assign(self, post: Dict[str, Any], raw_post_created_at: datetime):
        post_emb = np.frombuffer(post['embedding'], dtype=np.float32)
        
        active_incidents = self.db.get_active_incidents()
        
        best_match_id = None
        best_sim = -1.0
        
        for inc in active_incidents:
            if inc['embedding']:
                inc_emb = np.frombuffer(inc['embedding'], dtype=np.float32)
                sim = self._cosine_similarity(post_emb, inc_emb)
                
                # Location compatibility (if both have locations and they differ entirely, penalty)
                if post['primary_location'] and inc['primary_location']:
                    if post['primary_location'] != inc['primary_location']:
                        sim -= 0.2 # Penalty for different locations
                
                if sim > best_sim:
                    best_sim = sim
                    best_match_id = inc['incident_id']
                    
        if best_match_id and best_sim >= self.similarity_threshold:
            # Update existing incident
            # Find the incident object
            inc = next(i for i in active_incidents if i['incident_id'] == best_match_id)
            
            inc['post_count'] += 1
            
            # Simple severity/urgency rolling update (take highest)
            level_map = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "NORMAL": 1, "IMPORTANT": 2, "EMERGENCY": 3}
            
            if level_map.get(post['severity_level'], 0) > level_map.get(inc['severity_level'], 0):
                inc['severity_level'] = post['severity_level']
                inc['severity_score'] = post.get('severity_score')
                
            if level_map.get(post['urgency_level'], 0) > level_map.get(inc['urgency_level'], 0):
                inc['urgency_level'] = post['urgency_level']
                inc['urgency_score'] = post.get('urgency_score')
                
            if post['humanitarian'] != "not_humanitarian":
                inc['humanitarian_category'] = post['humanitarian'] # Update to latest
                
            # Location aggregation
            if post['primary_location']:
                locs_ranked = inc.get('locations_ranked') or {}
                if isinstance(locs_ranked, str):
                    import json
                    try:
                        locs_ranked = json.loads(locs_ranked)
                    except:
                        locs_ranked = {}
                
                loc_name = post['primary_location']
                locs_ranked[loc_name] = locs_ranked.get(loc_name, 0) + 1
                inc['locations_ranked'] = locs_ranked
                
                # Apply Phase 11B primary-location support rule (>= 0.2)
                # find top location
                top_loc = max(locs_ranked.items(), key=lambda x: x[1])
                if top_loc[1] / inc['post_count'] >= 0.2:
                    inc['primary_location'] = top_loc[0]
                    # Since we don't have the original lat/lon of that specific loc easily if it wasn't the current post,
                    # we can update coordinates if it matches current post or keep what we have.
                    if top_loc[0] == post['primary_location']:
                        inc['latitude'] = post.get('latitude')
                        inc['longitude'] = post.get('longitude')
                        inc['country'] = post.get('country')
                        inc['region'] = post.get('region')
                        inc['location_confidence'] = post.get('location_confidence')

            # Update last activity
            # We assume events arrive somewhat chronologically.
            inc_last = datetime.fromisoformat(inc['last_activity_at'].replace('Z', '+00:00'))
            if inc_last.tzinfo is None:
                from datetime import timezone
                inc_last = inc_last.replace(tzinfo=timezone.utc)
            if raw_post_created_at.tzinfo is None:
                from datetime import timezone
                raw_post_created_at = raw_post_created_at.replace(tzinfo=timezone.utc)

            if raw_post_created_at > inc_last:
                inc['last_activity_at'] = raw_post_created_at.isoformat()
                
            self.db.update_incident(inc)
            self.db.add_post_to_incident(best_match_id, post['post_id'])
            
            return best_match_id, "UPDATED"
        else:
            # Create new incident
            new_id = f"inc_{uuid.uuid4().hex[:8]}"
            
            locs_ranked = {}
            if post.get('primary_location'):
                locs_ranked[post['primary_location']] = 1
                
            new_inc = {
                'incident_id': new_id,
                'representative_text': post['processed_text'],
                'primary_location': post.get('primary_location'),
                'latitude': post.get('latitude'),
                'longitude': post.get('longitude'),
                'country': post.get('country'),
                'region': post.get('region'),
                'location_confidence': post.get('location_confidence'),
                'locations_ranked': locs_ranked,
                'severity_score': post.get('severity_score'),
                'severity_level': post['severity_level'],
                'urgency_score': post.get('urgency_score'),
                'urgency_level': post['urgency_level'],
                'confidence': post['info_conf'],
                'post_count': 1,
                'humanitarian_category': post['humanitarian'] if post['humanitarian'] != 'not_humanitarian' else None,
                'disaster_event': 'unknown', # Can be inferred from keywords later
                'first_seen_at': raw_post_created_at.isoformat(),
                'last_activity_at': raw_post_created_at.isoformat(),
                'status': 'ACTIVE',
                'embedding': post['embedding']
            }
            self.db.insert_incident(new_inc)
            self.db.add_post_to_incident(new_id, post['post_id'])
            return new_id, "CREATED"
