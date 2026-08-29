import pandas as pd
import numpy as np
from collections import Counter
from src.incident.incident_schema import IncidentCluster

class IncidentSummarizer:
    def __init__(self, config):
        self.config = config
        
        # Instantiate engines to reuse their level definitions
        from src.severity.rule_engine import SeverityEngine
        from src.severity.urgency_engine import UrgencyEngine
        self.sev_engine = SeverityEngine()
        self.urg_engine = UrgencyEngine()

    def summarize(self, df, labels, dist_matrix):
        """
        Groups df by cluster label (ignoring -1) and generates IncidentCluster objects.
        """
        incidents = []
        unique_labels = set(labels)
        
        print(f"Aggregating {len(unique_labels) - (1 if -1 in unique_labels else 0)} clusters...")
        
        for cluster_id in unique_labels:
            if cluster_id == -1:
                continue # Skip noise
                
            # Get indices and rows for this cluster
            indices = np.where(labels == cluster_id)[0]
            cluster_df = df.iloc[indices]
            
            # Sub-distance matrix for centrality
            sub_dist = dist_matrix[np.ix_(indices, indices)]
            
            # Combine heuristic for medoid selection:
            # Score = Centrality + Info_Confidence + (Severity/100) + (Urgency/100)
            centralities = 1.0 - (sub_dist.mean(axis=1) / (sub_dist.mean(axis=1).max() + 1e-9))
            if 'informativeness_confidence' in cluster_df.columns:
                info_confs = cluster_df['informativeness_confidence'].fillna(0.0).values
            else:
                info_confs = np.zeros(len(cluster_df))
            severities = cluster_df['severity_score'].fillna(0.0).values / 100.0
            urgencies = cluster_df['urgency_score'].fillna(0.0).values / 100.0
            
            combined_scores = centralities + info_confs + severities + urgencies
            medoid_idx_in_sub = np.argmax(combined_scores)
            rep_post = cluster_df.iloc[medoid_idx_in_sub]
            
            # Aggregate locations
            locations = [loc for loc in cluster_df['primary_location'] if pd.notna(loc)]
            loc_counts = Counter(locations)
            
            locations_ranked = {loc: count for loc, count in loc_counts.most_common()}
            primary_location = None
            
            if locations:
                top_loc, top_count = loc_counts.most_common(1)[0]
                if top_count / len(indices) >= 0.2:
                    primary_location = top_loc
            
            # Estimate lat/lon from primary location if possible
            lat, lon = None, None
            if primary_location:
                loc_rows = cluster_df[cluster_df['primary_location'] == primary_location]
                lats = loc_rows['latitude'].dropna()
                lons = loc_rows['longitude'].dropna()
                if len(lats) > 0:
                    lat = lats.median()
                    lon = lons.median()
                    
            # Categorizations
            events = [e for e in cluster_df['event'] if pd.notna(e)]
            primary_event = Counter(events).most_common(1)[0][0] if events else None
            
            hum_cats = cluster_df['humanitarian_category'].unique().tolist()
            if 'not_humanitarian' in hum_cats and len(hum_cats) > 1:
                hum_cats.remove('not_humanitarian')
                
            # Metric Aggregation
            sev_agg_method = self.config['aggregation']['severity_aggregation']
            urg_agg_method = self.config['aggregation']['urgency_aggregation']
            
            severity = float(np.percentile(cluster_df['severity_score'], 90) if sev_agg_method == 'percentile_90' else cluster_df['severity_score'].max())
            urgency = float(np.percentile(cluster_df['urgency_score'], 90) if urg_agg_method == 'percentile_90' else cluster_df['urgency_score'].max())
            
            sev_lvl = self.sev_engine.get_level(severity)
            urg_lvl = self.urg_engine.get_level(urgency)
            
            # Confidence
            # Based on cluster size and average cohesion (1 - distance)
            avg_distance = sub_dist.mean()
            cohesion = max(0.0, 1.0 - avg_distance)
            size_factor = min(1.0, len(indices) / 10.0) # plateaus at 10 posts
            confidence = float((cohesion * 0.7) + (size_factor * 0.3))
            
            incident = IncidentCluster(
                incident_id=int(cluster_id),
                representative_text=rep_post['text'],
                post_ids=cluster_df['id'].astype(str).tolist(),
                post_count=len(indices),
                locations=list(set(locations)),
                locations_ranked=locations_ranked,
                primary_location=primary_location,
                latitude=lat,
                longitude=lon,
                disaster_event=primary_event,
                humanitarian_categories=hum_cats,
                severity=severity,
                severity_level=sev_lvl,
                urgency=urgency,
                urgency_level=urg_lvl,
                confidence=confidence
            )
            
            incidents.append(incident)
            
        return incidents
