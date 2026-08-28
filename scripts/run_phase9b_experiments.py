"""Runner script for Phase 9B image model improvement experiments."""

import pandas as pd
import numpy as np
import time
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models

# IMPORTANT: Keep pandas import before torch to avoid Windows PyArrow/Torch DLL conflict.

from src.image.train_image_model import CrisisMMDDataset, calculate_class_weights
from src.image.transforms import get_train_transforms, get_eval_transforms
from src.evaluation.image_metrics import compute_metrics, plot_confusion_matrix, save_classification_report

def get_experiment_model(model_name="mobilenet_v3_small", num_classes=3):
    """
    Initializes a model for the experiments.
    """
    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head_params = list(model.classifier[-1].parameters())
        backbone_params = list(model.features.parameters()) + list(model.classifier[:-1].parameters())
        
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head_params = list(model.classifier[-1].parameters())
        backbone_params = list(model.features.parameters())
    else:
        raise ValueError(f"Model {model_name} not supported.")
        
    return model, head_params, backbone_params

def set_parameter_requires_grad(parameters, requires_grad):
    for param in parameters:
        param.requires_grad = requires_grad

def train_experiment(model_name, out_dir_name, batch_size=32):
    print(f"\n{'='*60}")
    print(f" EXPERIMENT: {model_name.upper()}")
    print(f"{'='*60}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    out_dir = Path(f"outputs/models/{out_dir_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load config for general settings
    with open("configs/image_model.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    torch.manual_seed(config['random_seed'])
    
    # Load data
    manifest_path = Path(config['manifest_path'])
    df = pd.read_csv(manifest_path)
    df = df[df['image_valid'] == True].copy()
    classes = df.drop_duplicates(subset=['label_id', 'label']).sort_values('label_id')['label'].tolist()
    
    train_df = df[df['split'] == 'train'].copy()
    dev_df = df[df['split'] == 'dev'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    train_dataset = CrisisMMDDataset(train_df, transform=get_train_transforms(config['image_size']))
    dev_dataset = CrisisMMDDataset(dev_df, transform=get_eval_transforms(config['image_size']))
    test_dataset = CrisisMMDDataset(test_df, transform=get_eval_transforms(config['image_size']))
    
    # Use specified batch size (useful for memory constraints)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=config['num_workers'])
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=config['num_workers'])
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=config['num_workers'])
    
    model, head_params, backbone_params = get_experiment_model(model_name, num_classes=len(classes))
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model Parameters: {total_params:,}")
    
    class_weights = calculate_class_weights(train_df).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    history = []
    best_f1 = 0.0
    best_model_path = out_dir / "best_model.pth"
    
    def run_epoch(epoch, num_epochs, phase_name, optimizer, is_train=True):
        nonlocal best_f1
        if is_train:
            model.train()
        else:
            model.eval()
            
        running_loss = 0.0
        all_preds, all_labels = [], []
        start_time = time.time()
        
        loader = train_loader if is_train else dev_loader
        
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            
            if is_train:
                optimizer.zero_grad()
                
            with torch.set_grad_enabled(is_train):
                if scaler:
                    with torch.amp.autocast('cuda'):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                if is_train:
                    if scaler:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                        
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        epoch_loss = running_loss / len(loader.dataset)
        metrics = compute_metrics(all_labels, all_preds)
        epoch_time = time.time() - start_time
        
        if is_train:
            print(f"[{phase_name}] Epoch {epoch+1}/{num_epochs} | Time: {epoch_time:.0f}s")
            print(f"  Train Loss: {epoch_loss:.4f} | Acc: {metrics['accuracy']:.4f}")
            return epoch_loss, metrics['accuracy']
        else:
            print(f"  Val Loss:   {epoch_loss:.4f} | Acc: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
            return epoch_loss, metrics['accuracy'], metrics['macro_f1']

    # --- Phase 1: Warmup Head (5 epochs) ---
    print("\n--- Phase 1: Classifier Head Warmup ---")
    set_parameter_requires_grad(backbone_params, False)
    set_parameter_requires_grad(head_params, True)
    
    optimizer_warmup = optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(5):
        t_loss, t_acc = run_epoch(epoch, 5, "Warmup", optimizer_warmup, is_train=True)
        v_loss, v_acc, v_f1 = run_epoch(epoch, 5, "Warmup", optimizer_warmup, is_train=False)
        
        history.append({
            "phase": "warmup", "epoch": epoch + 1,
            "train_loss": t_loss, "val_loss": v_loss,
            "train_acc": t_acc, "val_acc": v_acc, "val_macro_f1": v_f1
        })
        
        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'best_f1': best_f1, 'classes': classes
            }, best_model_path)
            print("  >> Saved new best model!")
            
    # --- Phase 2: Fine-tune Full Model (15 epochs) ---
    print("\n--- Phase 2: Full Model Fine-tuning ---")
    set_parameter_requires_grad(backbone_params, True)
    
    # Discriminative learning rates
    optimizer_ft = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-5},
        {'params': head_params, 'lr': 5e-4}
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=15)
    patience_counter = 0
    patience = 5
    
    for epoch in range(15):
        t_loss, t_acc = run_epoch(epoch, 15, "Fine-tune", optimizer_ft, is_train=True)
        v_loss, v_acc, v_f1 = run_epoch(epoch, 15, "Fine-tune", optimizer_ft, is_train=False)
        scheduler.step()
        
        history.append({
            "phase": "finetune", "epoch": epoch + 1,
            "train_loss": t_loss, "val_loss": v_loss,
            "train_acc": t_acc, "val_acc": v_acc, "val_macro_f1": v_f1
        })
        
        if v_f1 > best_f1:
            best_f1 = v_f1
            patience_counter = 0
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'best_f1': best_f1, 'classes': classes
            }, best_model_path)
            print("  >> Saved new best model!")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping triggered at fine-tune epoch {epoch+1}")
                break
                
    # --- Evaluation ---
    print("\nEvaluating best model on Test Set...")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_preds, test_labels, test_ids = [], [], []
    with torch.no_grad():
        for images, labels, image_ids in test_loader:
            images = images.to(device)
            if scaler:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
            else:
                outputs = model(images)
            _, preds = torch.max(outputs, 1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.numpy())
            test_ids.extend(image_ids)
            
    test_metrics = compute_metrics(test_labels, test_preds, classes=classes)
    
    print("\nTEST RESULTS:")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {test_metrics['weighted_f1']:.4f}")
    
    # Save artifacts
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    
    preds_df = pd.DataFrame({
        "image_id": test_ids, "true_label": test_labels, "pred_label": test_preds
    })
    preds_df['true_class'] = preds_df['true_label'].apply(lambda x: classes[x])
    preds_df['pred_class'] = preds_df['pred_label'].apply(lambda x: classes[x])
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)
    
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(test_labels, test_preds, classes, fig_dir / f"{out_dir_name}_confusion_matrix.png")
    save_classification_report(test_labels, test_preds, classes, out_dir / f"{out_dir_name}_classification_report.txt")
    
    return {
        "model": model_name,
        "dev_macro_f1": best_f1,
        "test_macro_f1": test_metrics['macro_f1'],
        "test_accuracy": test_metrics['accuracy'],
        "test_weighted_f1": test_metrics['weighted_f1']
    }

if __name__ == "__main__":
    import multiprocessing
    # This is safe for Windows
    multiprocessing.freeze_support()
    
    results = []
    
    # Experiment A
    res_a = train_experiment("mobilenet_v3_small", "image_damage_exp_a_mobilenetv3", batch_size=32)
    results.append(res_a)
    
    # Experiment B - Use batch size 16 to be safe with VRAM
    res_b = train_experiment("efficientnet_b0", "image_damage_exp_b_efficientnetb0", batch_size=16)
    results.append(res_b)
    
    # Add Original Baseline info for comparison
    results.append({
        "model": "mobilenet_v3_small_baseline",
        "dev_macro_f1": 0.4809,
        "test_macro_f1": 0.5154,
        "test_accuracy": 0.5974,
        "test_weighted_f1": 0.6142
    })
    
    results_df = pd.DataFrame(results)
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "phase9_model_selection.csv", index=False)
    
    print("\n" + "="*60)
    print(" EXPERIMENT RESULTS ")
    print("="*60)
    print(results_df.to_string())
