"""Phase 6: TF-IDF + Logistic Regression Baseline for Humanitarian Classification."""
from __future__ import annotations

import logging
import time
from pathlib import Path
import sys
import yaml

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.load_ml_data import load_ml_splits
from src.evaluation.humanitarian_metrics import evaluate_humanitarian_predictions, plot_humanitarian_confusion_matrix, format_metrics_summary

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def main():
    cfg_path = Path("configs/humanitarian.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info("Loading Humanitarian Splits...")
    splits = load_ml_splits(
        task=cfg["dataset"]["task"],
        processed_dir=cfg["dataset"]["processed_data_dir"],
        text_col=cfg["dataset"]["text_column"],
        label_col=cfg["dataset"]["label_column"],
        label_mapping=cfg["dataset"]["label_mapping"],
    )

    logger.info("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
    
    start_t = time.time()
    X_train_tfidf = vectorizer.fit_transform(splits.X_train)
    X_dev_tfidf = vectorizer.transform(splits.X_dev)
    X_test_tfidf = vectorizer.transform(splits.X_test)
    
    logger.info("Training Logistic Regression (class_weight='balanced')...")
    # Using max_iter=1000 since dataset is large and has 11 classes
    model = LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs")
    model.fit(X_train_tfidf, splits.y_train)
    train_time = time.time() - start_t
    logger.info(f"Training completed in {train_time:.2f}s")

    logger.info("Evaluating on Test Set...")
    y_pred = model.predict(X_test_tfidf)
    
    metrics = evaluate_humanitarian_predictions(
        y_true=splits.y_test,
        y_pred=y_pred,
        target_names=splits.target_names,
    )
    
    print(format_metrics_summary(metrics, model_name="Logistic Regression (Humanitarian)"))
    
    out_dir = Path(cfg["outputs"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save baseline metrics
    baseline_metrics = {
        "Model": "Logistic Regression (TF-IDF, Balanced)",
        "Accuracy": metrics["accuracy"],
        "Macro Precision": metrics["macro_precision"],
        "Macro Recall": metrics["macro_recall"],
        "Macro F1": metrics["macro_f1"],
        "Weighted F1": metrics["weighted_f1"],
        "Train Time (s)": round(train_time, 2),
    }
    pd.DataFrame([baseline_metrics]).to_csv(out_dir / "humanitarian_baseline_results.csv", index=False)
    
    fig_dir = Path(cfg["outputs"]["figures_dir"])
    plot_humanitarian_confusion_matrix(
        metrics["confusion_matrix"], 
        splits.target_names, 
        title="Confusion Matrix — Logistic Regression (Humanitarian)", 
        output_path=fig_dir / "humanitarian_confusion_matrix_baseline.png"
    )
    
    logger.info("Saving TF-IDF baseline model...")
    model_dir = Path("outputs/models")
    joblib.dump(vectorizer, model_dir / "humanitarian_tfidf_vectorizer.joblib")
    joblib.dump(model, model_dir / "humanitarian_logistic_regression.joblib")

if __name__ == "__main__":
    main()
