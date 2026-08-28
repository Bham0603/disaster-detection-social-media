"""Transformer Fine-Tuning Module for Phase 6 Humanitarian Classification.

Integrates DistilBERT with a custom Hugging Face Trainer subclass that supports
class-weighted CrossEntropyLoss to handle severe dataset imbalance.
"""
from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from sklearn.utils.class_weight import compute_class_weight

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.humanitarian_metrics import evaluate_humanitarian_predictions

logger = logging.getLogger(__name__)

def build_model(
    model_name_or_path: str,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> Any:
    from transformers import AutoModelForSequenceClassification

    logger.info("Initializing multi-class classification model from: '%s'...", model_name_or_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    return model

def compute_eval_metrics(eval_pred: Any, target_names: list[str]) -> dict[str, float]:
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = np.argmax(logits, axis=1)

    metrics = evaluate_humanitarian_predictions(
        y_true=labels,
        y_pred=preds,
        target_names=target_names,
    )

    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
    }

def train_transformer(
    model: Any,
    train_dataset: Any,
    dev_dataset: Any,
    tokenizer: Any,
    config: dict[str, Any],
    y_train: np.ndarray,
    target_names: list[str],
) -> tuple[Any, dict[str, Any]]:
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
    
    train_cfg = config.get("training", {})
    output_cfg = config.get("outputs", {})

    checkpoint_dir = Path(output_cfg.get("checkpoint_dir", "outputs/models/humanitarian_checkpoints"))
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

    # Compute class weights if configured
    use_weights = bool(train_cfg.get("use_class_weights", False))
    class_weights = None
    if use_weights:
        logger.info("Computing class weights from training distribution...")
        classes = np.unique(y_train)
        w = compute_class_weight("balanced", classes=classes, y=y_train)
        class_weights = torch.tensor(w, dtype=torch.float32)
        if use_cuda:
            class_weights = class_weights.to("cuda")

    class ClassWeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if class_weights is not None:
                loss_fct = nn.CrossEntropyLoss(weight=class_weights)
            else:
                loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    trainer_cls = ClassWeightedTrainer if use_weights else Trainer
    logger.info(f"Using trainer: {trainer_cls.__name__}")

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        compute_metrics=lambda ep: compute_eval_metrics(ep, target_names),
        callbacks=callbacks,
    )

    from transformers.trainer_utils import get_last_checkpoint
    import os

    last_checkpoint = None
    if os.path.isdir(checkpoint_dir):
        last_checkpoint = get_last_checkpoint(str(checkpoint_dir))

    logger.info("Starting Transformer multi-class fine-tuning...")
    start_time = time.perf_counter()
    if last_checkpoint is not None:
        logger.info(f"Resuming from checkpoint: {last_checkpoint}")
        train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        logger.info("No checkpoint found. Starting from scratch.")
        train_result = trainer.train()
    elapsed_time = time.perf_counter() - start_time

    train_metrics = train_result.metrics
    train_metrics["total_train_time_seconds"] = elapsed_time
    logger.info("Fine-tuning completed in %.2f seconds (%.2f minutes).", elapsed_time, elapsed_time / 60.0)

    best_model_dir = Path(output_cfg.get("best_model_dir", "outputs/models/humanitarian_transformer_best"))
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
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    model.to(device)
    model.eval()

    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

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
            probs = torch.softmax(outputs.logits, dim=-1)

            batch_preds = torch.argmax(probs, dim=-1).cpu().numpy()
            all_preds.extend(batch_preds)
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds, dtype=int), np.array(all_probs, dtype=float)
