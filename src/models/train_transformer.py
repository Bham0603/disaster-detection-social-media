"""Transformer Fine-Tuning Module for Crisis Informativeness Classification.

Integrates Hugging Face AutoModelForSequenceClassification with Trainer,
supporting:
- GPU acceleration with automatic FP16 mixed precision
- Evaluation callbacks calculating Accuracy, Macro F1, Weighted F1, ROC-AUC
- Early stopping based on validation Macro F1
- Safe checkpoint serialization and reload

Usage:
    from src.models.train_transformer import build_model, train_transformer, predict_transformer

    model = build_model("distilbert-base-uncased", num_labels=2)
    trainer, train_metrics = train_transformer(model, train_ds, dev_ds, tokenizer, config)
"""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

logger = logging.getLogger(__name__)


def build_model(
    model_name_or_path: str = "distilbert-base-uncased",
    num_labels: int = 2,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
) -> Any:
    """Instantiate a sequence classification Transformer model.

    Args:
        model_name_or_path: Hugging Face model hub ID or local directory.
        num_labels: Number of classification targets.
        id2label: Optional dictionary mapping integer IDs to string labels.
        label2id: Optional dictionary mapping string labels to integer IDs.

    Returns:
        AutoModelForSequenceClassification instance.
    """
    from transformers import AutoModelForSequenceClassification

    logger.info("Initializing sequence classification model from: '%s'...", model_name_or_path)

    id2label_map = id2label or {0: "not_informative", 1: "informative"}
    label2id_map = label2id or {"not_informative": 0, "informative": 1}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        id2label=id2label_map,
        label2id=label2id_map,
    )
    return model


def compute_eval_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute comprehensive evaluation metrics for Hugging Face Trainer.

    Args:
        eval_pred: EvalPrediction object with predictions (logits) and label_ids.

    Returns:
        Dictionary of computed validation metrics.
    """
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = np.argmax(logits, axis=1)

    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    macro_prec = float(precision_score(labels, preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(labels, preds, average="macro", zero_division=0))

    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
    }

    try:
        # Binary ROC-AUC using positive class probability
        if probs.shape[1] == 2:
            metrics["roc_auc"] = float(roc_auc_score(labels, probs[:, 1]))
    except Exception:
        metrics["roc_auc"] = 0.0

    return metrics


def train_transformer(
    model: Any,
    train_dataset: Any,
    dev_dataset: Any,
    tokenizer: Any,
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Fine-tune the Transformer model using Hugging Face Trainer.

    Args:
        model: Hugging Face SequenceClassification model.
        train_dataset: Training dataset.
        dev_dataset: Validation dataset.
        tokenizer: Tokenizer instance.
        config: Configuration dictionary.

    Returns:
        Tuple of (Trainer instance, training summary metrics dict).
    """
    from transformers import (
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    train_cfg = config.get("training", {})
    output_cfg = config.get("outputs", {})

    checkpoint_dir = Path(output_cfg.get("checkpoint_dir", "outputs/models/transformer_checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    use_fp16 = bool(train_cfg.get("fp16", True)) and use_cuda

    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    logger.info("Training device: %s (CUDA Available: %s, FP16: %s)", device_name, use_cuda, use_fp16)

    batch_size = int(train_cfg.get("per_device_train_batch_size", 16))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))
    num_epochs = int(train_cfg.get("num_train_epochs", 3))
    effective_batch = batch_size * grad_accum
    steps_per_epoch = max(1, len(train_dataset) // max(1, effective_batch))
    total_steps = steps_per_epoch * num_epochs
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    warmup_steps = int(total_steps * warmup_ratio)

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 32)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(train_cfg.get("learning_rate", 2.0e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        num_train_epochs=num_epochs,
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "linear")),
        fp16=use_fp16,
        eval_strategy=str(train_cfg.get("eval_strategy", "epoch")),
        save_strategy=str(train_cfg.get("save_strategy", "epoch")),
        save_total_limit=int(train_cfg.get("save_total_limit", 1)),
        load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", True)),
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "macro_f1")),
        greater_is_better=bool(train_cfg.get("greater_is_better", True)),
        seed=int(train_cfg.get("seed", 42)),
        logging_steps=int(train_cfg.get("logging_steps", 100)),
        dataloader_num_workers=int(train_cfg.get("dataloader_num_workers", 0)),
        report_to=["none"],
        disable_tqdm=False,
    )

    callbacks = []
    patience = int(train_cfg.get("early_stopping_patience", 2))
    if patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_eval_metrics,
        callbacks=callbacks,
    )

    logger.info("Starting Transformer fine-tuning...")
    start_time = time.perf_counter()
    train_result = trainer.train()
    elapsed_time = time.perf_counter() - start_time

    train_metrics = train_result.metrics
    train_metrics["total_train_time_seconds"] = elapsed_time
    logger.info("Fine-tuning completed in %.2f seconds (%.2f minutes).", elapsed_time, elapsed_time / 60.0)

    # Save best model to destination
    best_model_dir = Path(output_cfg.get("best_model_dir", "outputs/models/transformer_best"))
    best_model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving best model and tokenizer to: %s", best_model_dir)
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    return trainer, train_metrics


def predict_transformer(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    device: str | torch.device | None = None,
    max_length: int = 128,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate predictions and classification probabilities on raw texts.

    Args:
        model: Trained SequenceClassification model.
        tokenizer: Tokenizer instance.
        texts: Sequence of text strings.
        device: PyTorch device ('cuda' or 'cpu').
        max_length: Maximum sequence token length.
        batch_size: Batch size for inference chunks.

    Returns:
        Tuple of (y_pred: np.ndarray, y_prob: np.ndarray).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    model.to(device)
    model.eval()

    all_preds: list[int] = []
    all_probs: list[float] = []

    total_samples = len(texts)
    logger.info("Generating predictions for %d samples on %s (batch_size=%d)...", total_samples, device, batch_size)

    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            batch_texts = list(texts[i : i + batch_size])
            enc = tokenizer(
                batch_texts,
                max_length=max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

            batch_preds = torch.argmax(probs, dim=-1).cpu().numpy()
            batch_pos_probs = probs[:, 1].cpu().numpy()

            all_preds.extend(batch_preds)
            all_probs.extend(batch_pos_probs)

    return np.array(all_preds, dtype=int), np.array(all_probs, dtype=float)
