"""Pipeline for Phase 7 Severity and Urgency Analysis."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.signal_extractor import SignalExtractor
from src.severity.rule_engine import SeverityEngine
from src.severity.urgency_engine import UrgencyEngine
from src.features.tokenization import load_tokenizer
from transformers import AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("run_severity")

def predict_with_model(model, tokenizer, texts, device, max_length=128, batch_size=32):
    model.eval()
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = list(texts[i:i+batch_size])
            enc = tokenizer(batch_texts, max_length=max_length, padding=True, truncation=True, return_tensors="pt")
            
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            # Use max prob as confidence
            all_probs.extend(torch.max(probs, dim=-1)[0].cpu().numpy())
            
    return all_preds, all_probs

def main():
    logger.info("=================================================================")
    logger.info(" PHASE 7: SEVERITY AND URGENCY ANALYSIS ")
    logger.info("=================================================================")
    
    # 1. Load Data
    # We load the test split of the humanitarian dataset to use as a validation sample
    # (Since it's filtered to informative instances, we might also want to include some non-informative ones. 
    # Let's load the informativeness test set to get a mix).
    logger.info("Loading validation sample from informativeness test set...")
    df = pd.read_csv("data/processed/crisis_consolidated_informativeness_filtered_lang_en_test_processed.tsv", sep='\t')
    
    # Take a small random sample (e.g., 500) for human review to avoid massive manual inspection
    sample_df = df.sample(n=500, random_state=42).copy()
    texts = sample_df["text_processed"].tolist()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Predict Informativeness (Phase 5)
    logger.info("Loading Phase 5 model (Informativeness)...")
    info_model_path = "outputs/models/transformer_best"
    info_tokenizer = load_tokenizer(info_model_path)
    info_model = AutoModelForSequenceClassification.from_pretrained(info_model_path).to(device)
    info_id2label = info_model.config.id2label
    
    logger.info("Generating Informativeness predictions...")
    info_pred_ids, info_confs = predict_with_model(info_model, info_tokenizer, texts, device)
    info_preds = [info_id2label[i] for i in info_pred_ids]
    
    # 3. Predict Humanitarian Category (Phase 6)
    logger.info("Loading Phase 6 model (Humanitarian)...")
    hum_model_path = "outputs/models/humanitarian_transformer_best"
    hum_tokenizer = load_tokenizer(hum_model_path)
    hum_model = AutoModelForSequenceClassification.from_pretrained(hum_model_path).to(device)
    hum_id2label = hum_model.config.id2label
    
    logger.info("Generating Humanitarian predictions...")
    hum_pred_ids, hum_confs = predict_with_model(hum_model, hum_tokenizer, texts, device)
    hum_preds = [hum_id2label[i] for i in hum_pred_ids]
    
    # 4. Extract Signals and Calculate Severity/Urgency
    logger.info("Extracting signals and calculating scores...")
    signal_extractor = SignalExtractor()
    severity_engine = SeverityEngine()
    urgency_engine = UrgencyEngine()
    
    results = []
    
    for i, row in enumerate(sample_df.itertuples()):
        text = row.text_processed
        
        info_pred = info_preds[i]
        info_conf = info_confs[i]
        hum_pred = hum_preds[i]
        hum_conf = hum_confs[i]
        
        signals = signal_extractor.extract_signals(
            text=text,
            info_pred=info_pred,
            info_conf=info_conf,
            hum_pred=hum_pred,
            hum_conf=hum_conf
        )
        
        sev_score, sev_level, sev_expl = severity_engine.calculate_severity(signals)
        urg_score, urg_level, urg_expl = urgency_engine.calculate_urgency(signals)
        
        results.append({
            "id": row.id,
            "text_processed": text,
            "informativeness_prediction": info_pred,
            "informativeness_confidence": round(float(info_conf), 4),
            "humanitarian_prediction": hum_pred,
            "humanitarian_confidence": round(float(hum_conf), 4),
            "severity_score": sev_score,
            "severity_level": sev_level,
            "urgency_score": urg_score,
            "urgency_level": urg_level,
            "signals": str(signals),
            "severity_explanation": " | ".join(sev_expl),
            "urgency_explanation": " | ".join(urg_expl)
        })
        
    results_df = pd.DataFrame(results)
    
    # 5. Save results
    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(reports_dir / "phase7_validation_scores.csv", index=False)
    
    # 6. Generate Distribution Plots
    logger.info("Generating distribution plots...")
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    # Severity & Urgency Score Distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(results_df["severity_score"], bins=20, ax=axes[0], color='red', kde=True)
    axes[0].set_title("Severity Score Distribution")
    
    sns.histplot(results_df["urgency_score"], bins=20, ax=axes[1], color='orange', kde=True)
    axes[1].set_title("Urgency Score Distribution")
    
    plt.tight_layout()
    plt.savefig(fig_dir / "phase7_score_distributions.png")
    plt.close()
    
    # Severity & Urgency Levels Count
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(data=results_df, x="severity_level", order=["low", "moderate", "high"], ax=axes[0], palette="Reds")
    axes[0].set_title("Severity Levels Count")
    
    sns.countplot(data=results_df, x="urgency_level", order=["normal", "important", "emergency"], ax=axes[1], palette="Oranges")
    axes[1].set_title("Urgency Levels Count")
    
    plt.tight_layout()
    plt.savefig(fig_dir / "phase7_level_distributions.png")
    plt.close()
    
    # 7. Generate Example Report
    logger.info("Generating example reports...")
    generate_example_report(results_df, reports_dir / "phase7_examples.md")
    
    # 8. Generate Final Report
    logger.info("Generating final report...")
    generate_final_report(results_df, reports_dir / "phase7_severity_urgency_report.md")
    
    logger.info("Phase 7 Pipeline Completed Successfully.")

def generate_example_report(df: pd.DataFrame, output_path: Path):
    lines = ["# Phase 7: Severity and Urgency Example Analysis\n"]
    
    lines.append("## 1. Severity Examples\n")
    for level in ["low", "moderate", "high"]:
        lines.append(f"### Severity: {level.upper()}")
        subset = df[df["severity_level"] == level].head(2)
        for _, row in subset.iterrows():
            lines.append(f"**Text**: {row['text_processed']}")
            lines.append(f"- **Informativeness**: {row['informativeness_prediction']} ({row['informativeness_confidence']:.2f})")
            lines.append(f"- **Humanitarian**: {row['humanitarian_prediction']} ({row['humanitarian_confidence']:.2f})")
            lines.append(f"- **Score**: {row['severity_score']}")
            lines.append(f"- **Explanation**: {row['severity_explanation']}\n")
            
    lines.append("## 2. Urgency Examples\n")
    for level in ["normal", "important", "emergency"]:
        lines.append(f"### Urgency: {level.upper()}")
        subset = df[df["urgency_level"] == level].head(2)
        for _, row in subset.iterrows():
            lines.append(f"**Text**: {row['text_processed']}")
            lines.append(f"- **Informativeness**: {row['informativeness_prediction']} ({row['informativeness_confidence']:.2f})")
            lines.append(f"- **Humanitarian**: {row['humanitarian_prediction']} ({row['humanitarian_confidence']:.2f})")
            lines.append(f"- **Score**: {row['urgency_score']}")
            lines.append(f"- **Explanation**: {row['urgency_explanation']}\n")
            
    output_path.write_text("\n".join(lines), encoding="utf-8")

def generate_final_report(df: pd.DataFrame, output_path: Path):
    lines = [
        "# Phase 7: Severity and Urgency Analysis Report",
        "",
        "## 1. Objective",
        "Build a reproducible system that estimates Severity and Urgency for social media disaster posts without relying on fabricated ground-truth labels.",
        "",
        "## 2. Dataset Limitations & Academic Honesty",
        "> **IMPORTANT**: These severity and urgency scores are project-derived estimates and are not ground-truth labels from CrisisBench. We do not report supervised severity classification accuracy because no such ground truth exists.",
        "",
        "## 3. Signal Framework & Scoring Engines",
        "We utilize a hybrid Rule-Based + Model-Aware engine:",
        "- **Signal Extractor**: Extracts numeric quantities (casualties, injuries, missing, evacuations) and boolean keywords (emergency, damage, danger).",
        "- **Rule Engine**: Combines model predictions (Informativeness and Humanitarian Category) with their confidence levels to form a base score. The score is then boosted via the extracted lexical and numeric signals.",
        "- **Configuration**: All weights, base scores, and thresholds are fully transparent and controlled via `configs/severity.yaml`.",
        "",
        "## 4. Distribution Statistics (Validation Sample, n=500)",
        f"- **Low Severity**: {len(df[df['severity_level'] == 'low'])}",
        f"- **Moderate Severity**: {len(df[df['severity_level'] == 'moderate'])}",
        f"- **High Severity**: {len(df[df['severity_level'] == 'high'])}",
        f"",
        f"- **Normal Urgency**: {len(df[df['urgency_level'] == 'normal'])}",
        f"- **Important Urgency**: {len(df[df['urgency_level'] == 'important'])}",
        f"- **Emergency Urgency**: {len(df[df['urgency_level'] == 'emergency'])}",
        "",
        "## 5. Consistency & Monotonicity",
        "Programmatic tests (`tests/test_severity.py`, `tests/test_urgency.py`) ensure that the rule engine behaves predictably:",
        "- Adding casualties monotonically increases severity.",
        "- Emergency keywords monotonically increase urgency.",
        "- Uninformative posts cap severity and urgency.",
        "",
        "## 6. Limitations and Future Work",
        "The rule-based extraction handles straightforward formulations (e.g., '10 dead') but may miss complex natural language structures. Future improvements could involve zero-shot LLM prompts to accurately identify structured disaster metrics without supervised training."
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()
