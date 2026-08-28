"""Evaluation metrics for the image damage severity model."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

def compute_metrics(y_true, y_pred, classes=None):
    """
    Computes standard classification metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    
    # Macro metrics
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    
    # Weighted metrics
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        "accuracy": acc,
        "macro_precision": p_mac,
        "macro_recall": r_mac,
        "macro_f1": f1_mac,
        "weighted_f1": f1_wt
    }
    
    # Per-class metrics
    if classes is not None:
        p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
        metrics["per_class"] = {}
        for i, cls_name in enumerate(classes):
            metrics["per_class"][cls_name] = {
                "precision": p_cls[i],
                "recall": r_cls[i],
                "f1": f1_cls[i],
                "support": int(support[i])
            }
            
    return metrics

def plot_confusion_matrix(y_true, y_pred, classes, output_path):
    """
    Saves a confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Image Damage Severity')
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def save_classification_report(y_true, y_pred, classes, output_path):
    """
    Saves the full classification report to a text file.
    """
    report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Classification Report - Image Damage Severity\n")
        f.write("===========================================\n\n")
        f.write(report)
