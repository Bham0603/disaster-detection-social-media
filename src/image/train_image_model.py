"""Training loop for Phase 9 Image Damage Severity Classification."""

import os
import yaml
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as models
from PIL import Image
from pathlib import Path
import time

from src.image.transforms import get_train_transforms, get_eval_transforms
from src.evaluation.image_metrics import compute_metrics, plot_confusion_matrix, save_classification_report

class CrisisMMDDataset(Dataset):
    def __init__(self, manifest_df, transform=None):
        self.df = manifest_df
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label = row['label_id']
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # If an image fails, create a dummy black image
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label, row['image_id']

def get_model(model_name="mobilenet_v3_small", pretrained=True, num_classes=3):
    """
    Initializes a lightweight vision model.
    MobileNetV3 is chosen due to the 4GB VRAM constraint.
    """
    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        # Replace classification head
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        
        # We start by fine-tuning the whole model, but MobileNet is small enough 
        # to fit in 4GB easily.
    elif model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported.")
        
    return model

def calculate_class_weights(df):
    """Calculates class weights from the training set."""
    class_counts = df['label_id'].value_counts().sort_index().values
    total = class_counts.sum()
    # Using standard inverse frequency formula
    class_weights = total / (len(class_counts) * class_counts)
    return torch.FloatTensor(class_weights)

def train():
    print("=================================================================")
    print(" PHASE 9: TRAINING IMAGE MODEL ")
    print("=================================================================")
    
    # 1. Load config
    with open("configs/image_model.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    torch.manual_seed(config['random_seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 2. Load data manifest
    manifest_path = Path(config['manifest_path'])
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        
    df = pd.read_csv(manifest_path)
    df = df[df['image_valid'] == True].copy()
    
    # Extract classes mapping
    classes = df.drop_duplicates(subset=['label_id', 'label']).sort_values('label_id')['label'].tolist()
    
    # Splits
    train_df = df[df['split'] == 'train'].copy()
    dev_df = df[df['split'] == 'dev'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    print(f"Train: {len(train_df)}, Dev: {len(dev_df)}, Test: {len(test_df)}")
    
    # Datasets
    train_dataset = CrisisMMDDataset(train_df, transform=get_train_transforms(config['image_size']))
    dev_dataset = CrisisMMDDataset(dev_df, transform=get_eval_transforms(config['image_size']))
    test_dataset = CrisisMMDDataset(test_df, transform=get_eval_transforms(config['image_size']))
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, 
                              num_workers=config['num_workers'])
    dev_loader = DataLoader(dev_dataset, batch_size=config['batch_size'], shuffle=False, 
                            num_workers=config['num_workers'])
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, 
                             num_workers=config['num_workers'])
    
    # 3. Model setup
    model = get_model(config['model_name'], config['pretrained'], config['num_classes']).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {config['model_name']} | Total Parameters: {total_params:,}")
    
    # Class weights for imbalanced data
    if config['use_class_weights']:
        class_weights = calculate_class_weights(train_df).to(device)
        print(f"Computed Class Weights (Train ONLY): {class_weights.cpu().numpy()}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
        
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=float(config['weight_decay']))
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    out_dir = Path(config['output_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = out_dir / "best_model.pth"
    
    # 4. Training loop
    best_f1 = 0.0
    patience_counter = 0
    history = []
    
    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0.0
        train_preds, train_labels = [], []
        start_time = time.time()
        
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            if scaler:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
        train_loss /= len(train_loader.dataset)
        train_metrics = compute_metrics(train_labels, train_preds)
        
        # Validation
        model.eval()
        dev_loss = 0.0
        dev_preds, dev_labels = [], []
        
        with torch.no_grad():
            for images, labels, _ in dev_loader:
                images, labels = images.to(device), labels.to(device)
                if scaler:
                    with torch.amp.autocast('cuda'):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                dev_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                dev_preds.extend(preds.cpu().numpy())
                dev_labels.extend(labels.cpu().numpy())
                
        dev_loss /= len(dev_loader.dataset)
        dev_metrics = compute_metrics(dev_labels, dev_preds)
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{config['epochs']} | Time: {epoch_time:.0f}s")
        print(f"Train Loss: {train_loss:.4f} | Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss:   {dev_loss:.4f} | Acc: {dev_metrics['accuracy']:.4f} | Macro F1: {dev_metrics['macro_f1']:.4f}")
        
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": dev_loss,
            "train_acc": train_metrics['accuracy'],
            "val_acc": dev_metrics['accuracy'],
            "val_macro_f1": dev_metrics['macro_f1']
        })
        
        # Early stopping & Checkpointing
        if dev_metrics['macro_f1'] > best_f1:
            best_f1 = dev_metrics['macro_f1']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'classes': classes
            }, best_model_path)
            print(">> Saved new best model!")
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    # 5. Evaluate on Test Set
    print("\nEvaluating best model on Test Set...")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_preds, test_labels, test_ids = [], [], []
    with torch.no_grad():
        for images, labels, image_ids in test_loader:
            images = images.to(device)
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
    
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot learning curves
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history_df['epoch'], history_df['train_loss'], label='Train')
    plt.plot(history_df['epoch'], history_df['val_loss'], label='Val')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history_df['epoch'], history_df['train_acc'], label='Train Acc')
    plt.plot(history_df['epoch'], history_df['val_acc'], label='Val Acc')
    plt.plot(history_df['epoch'], history_df['val_macro_f1'], label='Val Macro F1')
    plt.title('Metrics')
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "phase9_training_curves.png")
    plt.close()
    
    # Test Predictions
    preds_df = pd.DataFrame({
        "image_id": test_ids,
        "true_label": test_labels,
        "pred_label": test_preds
    })
    preds_df['true_class'] = preds_df['true_label'].apply(lambda x: classes[x])
    preds_df['pred_class'] = preds_df['pred_label'].apply(lambda x: classes[x])
    preds_df.to_csv(out_dir / "test_predictions.csv", index=False)
    
    plot_confusion_matrix(test_labels, test_preds, classes, fig_dir / "phase9_confusion_matrix.png")
    save_classification_report(test_labels, test_preds, classes, out_dir / "classification_report.txt")
    
    print(f"Training artifacts saved to {out_dir}")

if __name__ == "__main__":
    train()
