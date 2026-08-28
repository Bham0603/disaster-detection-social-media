import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def generate_error_report(df: pd.DataFrame, output_path: Path):
    """
    Analyzes the structured location output dataframe and generates a markdown report.
    """
    total_posts = df['id'].nunique()
    
    # Posts with at least one location vs none
    df_locs = df[df['location_text'].notnull()]
    posts_with_locs = df_locs['id'].nunique()
    
    # Geocoding stats
    geo_stats = df_locs['geocoding_status'].value_counts()
    
    # Top locations
    top_locations = df_locs['location_normalized'].value_counts().head(10)
    
    # Find potential errors/ambiguities (high NER confidence, low final confidence, or unresolved)
    potential_errors = df_locs[df_locs['geocoding_status'] == 'unresolved_offline'].head(10)
    
    lines = [
        "# Phase 8: Location Extraction and Geospatial Intelligence Report",
        "",
        "## 1. Objective",
        "Extract geographic information from disaster-related social-media posts without fabricating coordinates for unstructured locations.",
        "",
        "## 2. Methodology",
        "- **NER Model**: `dslim/bert-base-NER` (Hugging Face pipeline) for extracting LOC entities.",
        "- **Validation & Gazetteer**: `geonamescache` for offline matching of countries, cities, and states.",
        "- **Geocoding**: Offline resolution based strictly on population heuristics from `geonamescache`.",
        "- **Confidence**: Base NER confidence is boosted (+0.3) if the location exists in the gazetteer, penalized (-0.1) otherwise.",
        "",
        "## 3. Detection Statistics",
        f"- **Total Posts Processed**: {total_posts}",
        f"- **Posts containing locations**: {posts_with_locs} ({posts_with_locs/total_posts*100:.1f}%)",
        f"- **Total Location Mentions Extracted**: {len(df_locs)}",
        "",
        "## 4. Geocoding Performance",
        "*(Note: Since we use an offline subset gazetteer, coverage of small towns is limited by design.)*",
        "Status counts:"
    ]
    
    for k, v in geo_stats.items():
        lines.append(f"- **{k}**: {v}")
        
    lines.extend([
        "",
        "## 5. Top Detected Locations"
    ])
    
    for loc, count in top_locations.items():
        lines.append(f"- {loc.title()}: {count}")
        
    lines.extend([
        "",
        "## 6. Error Analysis & Ambiguities",
        "Locations that were detected by NER but failed offline geocoding (Potential false positives or small towns not in offline DB):"
    ])
    
    for _, row in potential_errors.iterrows():
        lines.append(f"- **{row['location_text']}** (in text: *\"{row['text_processed'][:50]}...\"*)")
        
    lines.extend([
        "",
        "## 7. Limitations & Future Improvements",
        "- **Offline Limitations**: `geonamescache` only tracks cities with populations generally > 15,000. Small villages mentioned in crises will be detected by NER but marked as `unresolved_offline`.",
        "- **No Global Coordinates Context**: When a city like 'Springfield' is mentioned, we pick the one with the highest global population. To improve, we would need to intersect the context of the tweet with a bounding box of the disaster event.",
        "- **No Ground Truth**: CrisisBench does not offer span-level location ground truth. Evaluation is purely manual inspection."
    ])
    
    output_path.write_text("\n".join(lines), encoding="utf-8")
    
    # Generate simple chart
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    top_locations.plot(kind='bar', color='steelblue')
    plt.title("Top 10 Detected Locations")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(fig_dir / "phase8_top_locations.png")
    plt.close()
