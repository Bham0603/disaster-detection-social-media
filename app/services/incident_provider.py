import pandas as pd
from pathlib import Path
import yaml
import reverse_geocoder as rg
import os

from app.services.incident_contract import normalize_incident_dataframe

def load_config():
    config_path = "configs/dashboard.yaml"
    if not os.path.exists(config_path):
        # Provide fallback defaults
        return {
            'paths': {'incident_data': 'outputs/incident_clusters.csv'},
            'map': {'default_center': [20.0, 0.0], 'default_zoom': 2}
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class IncidentProvider:
    def __init__(self, config=None):
        self.config = config or load_config()
        self.data_path = self.config['paths']['incident_data']
        self._df = None
        
    def _load_data(self):
        if self._df is not None:
            return self._df
            
        if not Path(self.data_path).exists():
            return pd.DataFrame()
            
        df = pd.read_csv(self.data_path)
        
        # Reverse geocode for country/region if coords exist
        if 'latitude' in df.columns and 'longitude' in df.columns:
            valid_coords = df.dropna(subset=['latitude', 'longitude']).copy()
            if not valid_coords.empty:
                coords = tuple(zip(valid_coords['latitude'], valid_coords['longitude']))
                results = rg.search(coords)
                
                valid_coords['country'] = [res['cc'] for res in results]
                valid_coords['region'] = [res['admin1'] for res in results]
                
                # Map back to main df
                df.loc[valid_coords.index, 'country'] = valid_coords['country']
                df.loc[valid_coords.index, 'region'] = valid_coords['region']
                
        # The dashboard contract retains unknown values as null.  In
        # particular, no default numeric values are inserted for confidence,
        # post count, severity, or urgency.
        self._df = normalize_incident_dataframe(df)
        return self._df
        
    def get_incidents(self):
        return self._load_data()
        
    def search_incidents(self, filters):
        df = self.get_incidents()
        if df.empty:
            return df
            
        mask = pd.Series(True, index=df.index)
        
        if filters.get('severity_levels'):
            mask &= df['severity_level'].isin(filters['severity_levels'])
            
        if filters.get('urgency_levels'):
            mask &= df['urgency_level'].isin(filters['urgency_levels'])
            
        if filters.get('events'):
            mask &= df['disaster_event'].isin(filters['events'])
            
        if filters.get('countries'):
            mask &= df['country'].isin(filters['countries'])
            
        if filters.get('regions'):
            mask &= df['region'].isin(filters['regions'])
            
        if filters.get('categories'):
            cat_mask = pd.Series(False, index=df.index)
            for c in filters['categories']:
                cat_mask |= df['humanitarian_category'].str.contains(c, na=False)
            if filters['categories']:
                mask &= cat_mask
                
        if filters.get('min_confidence') is not None:
            confidence = pd.to_numeric(df['confidence'], errors='coerce')
            mask &= confidence.notna() & (confidence >= filters['min_confidence'])
            
        if filters.get('min_post_count') is not None:
            post_count = pd.to_numeric(df['post_count'], errors='coerce')
            mask &= post_count.notna() & (post_count >= filters['min_post_count'])
            
        if filters.get('search_text'):
            q = filters['search_text'].lower()
            text_mask = (
                df['representative_text'].str.lower().str.contains(q, na=False) |
                df['primary_location'].str.lower().str.contains(q, na=False) |
                df['disaster_event'].str.lower().str.contains(q, na=False) |
                df['incident_id'].astype(str).str.contains(q, na=False)
            )
            mask &= text_mask
            
        return df[mask]
