import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_distances

class HybridClusterer:
    def __init__(self, config):
        self.config = config
        self.semantic_w = config['model']['semantic_weight']
        self.location_w = config['model']['location_weight']
        self.event_w = config['model']['event_weight']
        self.cat_w = config['model']['category_weight']
        
    def build_distance_matrix(self, df, embeddings):
        """
        Builds the N x N hybrid distance matrix.
        """
        n = len(df)
        print(f"Building hybrid distance matrix for {n} posts...")
        
        # 1. Semantic Distance
        # Since embeddings are normalized, we can use 1 - (dot product) or sklearn's cosine_distances
        # cosine_distances returns values between 0 and 2.
        dist_matrix = cosine_distances(embeddings) * self.semantic_w
        
        # We need to extract lists to avoid slow pandas lookups
        primary_locs = df['primary_location'].tolist()
        events = df['event'].tolist() if 'event' in df.columns else [None]*n
        categories = df['humanitarian_category'].tolist()
        
        # 2. Location & Category Penalties
        # We iterate over the upper triangle to compute penalties
        for i in range(n):
            for j in range(i+1, n):
                penalty = 0.0
                
                # Location Penalty
                loc_i, loc_j = primary_locs[i], primary_locs[j]
                if pd.notna(loc_i) and pd.notna(loc_j):
                    if loc_i != loc_j:
                        penalty += self.location_w
                        
                # Event Penalty
                ev_i, ev_j = events[i], events[j]
                if pd.notna(ev_i) and pd.notna(ev_j):
                    if ev_i != ev_j:
                        penalty += self.event_w
                        
                # Category Penalty
                cat_i, cat_j = categories[i], categories[j]
                if cat_i != cat_j:
                    penalty += self.cat_w
                
                # Apply penalty symmetrically
                dist_matrix[i, j] += penalty
                dist_matrix[j, i] += penalty
                
        return dist_matrix

    def fit_predict(self, df, embeddings):
        dist_matrix = self.build_distance_matrix(df, embeddings)
        
        print(f"Running HDBSCAN...")
        hdbscan = HDBSCAN(
            min_cluster_size=self.config['clustering']['min_cluster_size'],
            min_samples=self.config['clustering']['min_samples'],
            cluster_selection_epsilon=self.config['clustering']['cluster_selection_epsilon'],
            metric=self.config['clustering']['metric']
        )
        
        # When metric='precomputed', HDBSCAN expects X to be the distance matrix
        labels = hdbscan.fit_predict(dist_matrix)
        
        return labels, dist_matrix
