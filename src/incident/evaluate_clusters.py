import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import silhouette_score
import random

def evaluate_clusters(dist_matrix, labels, incidents, out_dir):
    """
    Computes intrinsic metrics and generates manual validation sample.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Intrinsic Metrics
    # Exclude noise for silhouette score
    mask = labels != -1
    sil_score = 0.0
    if len(set(labels[mask])) > 1:
        # We must use precomputed distance matrix
        sub_dist = dist_matrix[mask][:, mask]
        sil_score = silhouette_score(sub_dist, labels[mask], metric='precomputed')
        
    num_clusters = len(incidents)
    noise_count = np.sum(labels == -1)
    
    print(f"Intrinsic Evaluation:")
    print(f"  Total Clusters: {num_clusters}")
    print(f"  Noise Points: {noise_count} ({(noise_count/len(labels))*100:.1f}%)")
    print(f"  Silhouette Score (excluding noise): {sil_score:.4f}")
    
    # 2. Manual Validation Sample
    # Sample up to 10 clusters for review
    sample_size = min(10, len(incidents))
    sampled_incidents = random.sample(incidents, sample_size)
    
    md_content = f"# Phase 11 Manual Validation Sample\n\n"
    md_content += f"**Silhouette Score:** {sil_score:.4f}\n"
    md_content += f"**Total Clusters:** {num_clusters} | **Noise Points:** {noise_count}\n\n"
    
    for inc in sampled_incidents:
        md_content += f"## Incident #{inc.incident_id}\n"
        md_content += f"- **Primary Location:** {inc.primary_location}\n"
        md_content += f"- **Event:** {inc.disaster_event}\n"
        md_content += f"- **Post Count:** {inc.post_count}\n"
        md_content += f"- **Severity / Urgency:** {inc.severity:.1f} ({inc.severity_level}) / {inc.urgency:.1f} ({inc.urgency_level})\n"
        md_content += f"- **Categories:** {', '.join(inc.humanitarian_categories)}\n\n"
        md_content += f"**Representative Text:**\n> {inc.representative_text}\n\n"
        md_content += "---\n\n"
        
    with open(out_path / "phase11_manual_validation.md", "w", encoding="utf-8") as f:
        f.write(md_content)
        
    return {
        "silhouette_score": sil_score,
        "num_clusters": num_clusters,
        "noise_count": noise_count
    }
