"""Error analysis for Phase 9 Image Damage Severity Classification."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

def analyze_errors(predictions_csv="outputs/models/image_damage_best/test_predictions.csv",
                   manifest_csv="data/processed/phase9_image_manifest.csv",
                   out_report="outputs/reports/phase9_error_analysis.md",
                   out_csv="outputs/reports/phase9_error_analysis.csv"):
    
    print("=================================================================")
    print(" PHASE 9: IMAGE ERROR ANALYSIS ")
    print("=================================================================")
    
    pred_path = Path(predictions_csv)
    if not pred_path.exists():
        print(f"Predictions file not found: {pred_path}")
        return
        
    preds = pd.read_csv(pred_path)
    manifest = pd.read_csv(manifest_csv)
    
    # Merge to get event_name and image_path
    df = pd.merge(preds, manifest[['image_id', 'event_name', 'image_path']], on='image_id', how='left')
    
    # Find errors
    errors = df[df['true_label'] != df['pred_label']].copy()
    
    print(f"Total test instances: {len(df)}")
    print(f"Total errors: {len(errors)} ({(len(errors)/len(df))*100:.1f}%)")
    
    # Analyze errors by true class
    error_summary = []
    error_summary.append("# Phase 9: Image Error Analysis")
    error_summary.append(f"\n- **Total Test Images**: {len(df)}")
    error_summary.append(f"- **Total Misclassified**: {len(errors)}")
    error_summary.append(f"- **Overall Error Rate**: {(len(errors)/len(df))*100:.1f}%\n")
    
    error_summary.append("## Errors by True Class")
    for true_cls in df['true_class'].unique():
        cls_total = len(df[df['true_class'] == true_cls])
        cls_errors = len(errors[errors['true_class'] == true_cls])
        if cls_total > 0:
            rate = (cls_errors / cls_total) * 100
            error_summary.append(f"- **{true_cls}**: {cls_errors} errors out of {cls_total} ({rate:.1f}%)")
            
    # Common confusions
    error_summary.append("\n## Top Confusion Pairs (True -> Predicted)")
    confusions = errors.groupby(['true_class', 'pred_class']).size().reset_index(name='count')
    confusions = confusions.sort_values('count', ascending=False)
    for _, row in confusions.iterrows():
        error_summary.append(f"- **{row['true_class']}** predicted as **{row['pred_class']}**: {row['count']} times")
        
    # Analyze errors by event
    error_summary.append("\n## Errors by Disaster Event")
    event_errors = errors.groupby('event_name').size().reset_index(name='error_count')
    event_totals = df.groupby('event_name').size().reset_index(name='total_count')
    event_stats = pd.merge(event_errors, event_totals, on='event_name')
    event_stats['error_rate'] = (event_stats['error_count'] / event_stats['total_count']) * 100
    event_stats = event_stats.sort_values('error_rate', ascending=False)
    
    for _, row in event_stats.iterrows():
        error_summary.append(f"- **{row['event_name']}**: {row['error_count']}/{row['total_count']} ({row['error_rate']:.1f}%)")
        
    # Save CSV
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out_csv, index=False)
    
    # Save markdown report
    with open(out_report, "w", encoding="utf-8") as f:
        f.write("\n".join(error_summary))
        
    print(f"Error analysis saved to {out_report} and {out_csv}")

if __name__ == "__main__":
    analyze_errors()
