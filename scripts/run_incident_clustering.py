import pandas as pd
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from src.incident.build_incident_inputs import build_inputs
from src.incident.semantic_embeddings import get_or_create_embeddings
from src.incident.clustering import HybridClusterer
from src.incident.incident_summarizer import IncidentSummarizer
from src.incident.evaluate_clusters import evaluate_clusters

def plot_visualizations(incidents, out_dir):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Extract data for plotting
    sizes = [inc.post_count for inc in incidents]
    severities = [inc.severity for inc in incidents]
    urgencies = [inc.urgency for inc in incidents]
    
    # 1. Cluster size distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(sizes, bins=30, kde=True)
    plt.title("Cluster Size Distribution")
    plt.xlabel("Number of Posts")
    plt.ylabel("Frequency")
    plt.savefig(out_path / "cluster_size_dist.png")
    plt.close()
    
    # 2. Severity & Urgency Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(severities, bins=20, color="red", alpha=0.5, label="Severity", kde=True)
    sns.histplot(urgencies, bins=20, color="orange", alpha=0.5, label="Urgency", kde=True)
    plt.title("Incident Severity and Urgency Distribution")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.savefig(out_path / "severity_urgency_dist.png")
    plt.close()

def main():
    print("==================================================")
    print(" PHASE 11: INCIDENT CLUSTERING PIPELINE")
    print("==================================================")
    
    config_path = "configs/incident_clustering.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    inputs_path = Path(config['paths']['unified_inputs'])
    
    # Step 1 & 2: Load / Build Inputs
    if inputs_path.exists():
        print(f"Loading existing inputs from {inputs_path}")
        df = pd.read_csv(inputs_path)
    else:
        print(f"Building unified inputs from Phase 5-10 models...")
        df = build_inputs(config_path)
        
    # Step 3: Embeddings
    print("Generating semantic embeddings...")
    texts = df['processed_text'].fillna("").tolist()
    embeddings = get_or_create_embeddings(texts, config['paths']['embeddings_cache'], config['model']['embedding_model'])
    
    # Step 4-7: Clustering
    print("Applying hybrid HDBSCAN clustering...")
    clusterer = HybridClusterer(config)
    labels, dist_matrix = clusterer.fit_predict(df, embeddings)
    
    # Step 8-10: Summarization
    print("Building Incident summaries...")
    summarizer = IncidentSummarizer(config)
    incidents = summarizer.summarize(df, labels, dist_matrix)
    
    # Step 13-14: Evaluation & Validation
    print("Evaluating clusters...")
    metrics = evaluate_clusters(dist_matrix, labels, incidents, config['paths']['reports_dir'])
    
    # Step 16: Visualization
    print("Generating visualizations...")
    plot_visualizations(incidents, config['paths']['figures_dir'])
    
    # Step 17: Save Map-Ready Output
    print("Saving map-ready output...")
    clusters_df = pd.DataFrame([{
        "incident_id": inc.incident_id,
        "representative_text": inc.representative_text,
        "post_count": inc.post_count,
        "primary_location": inc.primary_location,
        "latitude": inc.latitude,
        "longitude": inc.longitude,
        "severity_score": inc.severity,
        "severity_level": inc.severity_level,
        "urgency_score": inc.urgency,
        "urgency_level": inc.urgency_level,
        "confidence": inc.confidence,
        "disaster_event": inc.disaster_event,
        "humanitarian_category": ", ".join(inc.humanitarian_categories) if inc.humanitarian_categories else ""
    } for inc in incidents])
    
    out_csv = Path(config['paths']['incident_clusters'])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clusters_df.to_csv(out_csv, index=False)
    
    # Step 24: Academic Report
    report = f"""# Phase 11: Incident Detection and Clustering Report

## 1. Objective
Convert individual social-media posts into meaningful disaster incident clusters.

## 2. Methodology
- **Input Data:** Informative subset of the test dataset. Total posts processed: {len(df)}
- **Embedding Model:** {config['model']['embedding_model']}
- **Clustering Algorithm:** {config['clustering']['algorithm'].upper()}
- **Hybrid Similarity:** Custom distance matrix combining Semantic (weight {config['model']['semantic_weight']}), Location (weight {config['model']['location_weight']}), Event (weight {config['model']['event_weight']}), and Category (weight {config['model']['category_weight']}) penalties.
- **Severity Aggregation:** {config['aggregation']['severity_aggregation']}

## 3. Incident Statistics
- **Total Incidents Discovered:** {metrics['num_clusters']}
- **Noise / Unclustered Posts:** {metrics['noise_count']} ({(metrics['noise_count'] / len(df))*100:.1f}%)
- **Intrinsic Validation (Silhouette Score):** {metrics['silhouette_score']:.4f}

## 4. Limitations & Real-Time Prep
- **Limitations:** No timestamp clustering is performed in this offline dataset due to lack of structured datetimes in CrisisBench. Locations without coordinates rely on semantic grouping.
- **Future Real-Time Integration:** The `HybridClusterer` distance function can be used dynamically via `assign_post_to_incident(post)` where a new post computes its distance against existing active cluster medoids, assigning it to the nearest valid cluster if distance < threshold.

## 5. Outputs
- Map-ready CSV: `{out_csv}`
- Visualizations saved in: `{config['paths']['figures_dir']}`
- Manual validation sample: `{config['paths']['reports_dir']}/phase11_manual_validation.md`
"""
    
    with open(f"{config['paths']['reports_dir']}/phase11_incident_clustering_report.md", "w") as f:
        f.write(report)
        
    print("\nPHASE 11 COMPLETE\n\nSTOP.")

if __name__ == "__main__":
    main()
