import os
import yaml
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from pathlib import Path
import time
import json

from src.image.transforms import get_train_transforms, get_eval_transforms
from src.multimodal.dataset import MultimodalDataset
from src.multimodal.fusion_model import MultimodalFusionModel
from src.multimodal.train_multimodal import train_epoch, eval_epoch
from src.evaluation.multimodal_metrics import compute_multimodal_metrics, generate_comparison_report, plot_confusion_matrix
from src.multimodal.error_analysis import analyze_errors

def main():
    print("Starting Phase 10 Multimodal Pipeline...")
    
    with open("configs/multimodal.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Data
    df = pd.read_csv(config['paths']['manifest'])
    df_train = df[df['split'] == 'train']
    df_dev = df[df['split'] == 'dev']
    df_test = df[df['split'] == 'test']
    
    # Create class name mapping based on label_id mapping
    # 0 = little_or_no, 1 = mild, 2 = severe (from previous phases)
    label_mapping_df = df_train[['label', 'label_id']].drop_duplicates().sort_values('label_id')
    class_names = label_mapping_df['label'].tolist()
    
    tokenizer = AutoTokenizer.from_pretrained(config['model']['text_encoder'])
    train_transform = get_train_transforms(image_size=224)
    eval_transform = get_eval_transforms(image_size=224)
    
    train_ds = MultimodalDataset(df_train, tokenizer, train_transform)
    dev_ds = MultimodalDataset(df_dev, tokenizer, eval_transform)
    test_ds = MultimodalDataset(df_test, tokenizer, eval_transform)
    
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)
    
    results_dict = {}
    test_predictions_dict = {}
    
    def run_experiment(exp_name, missing_modality_train=None, use_modality_dropout=False):
        print(f"\n============================================================")
        print(f" RUNNING EXPERIMENT: {exp_name}")
        print(f"============================================================")
        
        model = MultimodalFusionModel(
            text_model_name=config['model']['text_encoder'],
            image_pretrained_path=config['model']['image_pretrained_path'],
            text_dim=config['model']['text_embedding_dim'],
            image_dim=config['model']['image_embedding_dim'],
            projection_dim=config['model']['projection_dim'],
            fusion_hidden_dim=config['model']['fusion_hidden_dim'],
            num_classes=config['model']['num_classes'],
            dropout=config['model']['dropout'],
            freeze_text=True, # Initially frozen text
            freeze_image=True # Initially frozen image
        ).to(device)
        
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=float(config['training']['learning_rate']),
            weight_decay=float(config['training']['weight_decay'])
        )
        criterion = nn.CrossEntropyLoss()
        scaler = torch.cuda.amp.GradScaler(enabled=config['training']['mixed_precision'])
        
        best_dev_f1 = 0.0
        patience_counter = 0
        best_model_state = None
        
        mod_dropout_prob = config['model']['modality_dropout_prob'] if use_modality_dropout else 0.0
        
        start_time = time.time()
        for epoch in range(config['training']['epochs']):
            print(f"\n[Epoch {epoch+1}/{config['training']['epochs']}]")
            
            # Hack for forcing modality missing in training by dropping the opposite modality 100%
            if missing_modality_train == 'image':
                # Force drop image by setting dropout prob for image to 1.0 logic.
                # Actually we can just pass mod_dropout_prob = 0, but modify train_epoch to support fixed masks.
                # Since we didn't add missing_modality_train to train_epoch, we'll patch it locally or just pass.
                # Wait, train_epoch does not have missing_modality_train. I will re-implement the train_epoch call.
                pass
            
            model.train()
            running_loss = 0.0
            optimizer.zero_grad()
            
            for i, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                pixel_values = batch['pixel_values'].to(device)
                labels = batch['label'].to(device)
                batch_size = input_ids.size(0)
                
                text_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
                image_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
                
                if missing_modality_train == 'image':
                    image_mask.fill_(False)
                elif missing_modality_train == 'text':
                    text_mask.fill_(False)
                elif mod_dropout_prob > 0.0:
                    rand_vals = torch.rand(batch_size, device=device)
                    text_mask[rand_vals < mod_dropout_prob] = False
                    image_mask[(rand_vals >= mod_dropout_prob) & (rand_vals < 2 * mod_dropout_prob)] = False
                
                with torch.cuda.amp.autocast(enabled=config['training']['mixed_precision']):
                    logits = model(input_ids, attention_mask, pixel_values, text_mask, image_mask)
                    loss = criterion(logits, labels) / config['training']['gradient_accumulation_steps']
                    
                scaler.scale(loss).backward()
                if (i + 1) % config['training']['gradient_accumulation_steps'] == 0 or (i + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                
                running_loss += loss.item() * config['training']['gradient_accumulation_steps']
                
            train_loss = running_loss / len(train_loader)
            
            # Eval
            val_loss, val_f1, _, _, _ = eval_epoch(model, dev_loader, criterion, device, missing_modality=missing_modality_train)
            print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Macro F1: {val_f1:.4f}")
            
            if val_f1 > best_dev_f1:
                best_dev_f1 = val_f1
                best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
                patience_counter = 0
                print("  >> Saved new best model!")
            else:
                patience_counter += 1
                if patience_counter >= config['training']['early_stopping_patience']:
                    print(f"  Early stopping triggered.")
                    break
                    
        train_time = time.time() - start_time
        
        # Load best model for testing
        model.load_state_dict(best_model_state)
        
        # Evaluate on Test Set
        test_loss, test_f1, test_labels, test_preds, test_ids = eval_epoch(model, test_loader, criterion, device, missing_modality=missing_modality_train)
        metrics = compute_multimodal_metrics(test_labels, test_preds, class_names)
        
        print("\nTEST RESULTS:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        
        metrics['training_time'] = train_time
        params = sum(p.numel() for p in model.parameters())
        metrics['parameters'] = params
        
        results_dict[exp_name] = metrics
        
        # Save predictions for error analysis
        df_preds = pd.DataFrame({
            "tweet_id": test_ids,
            "true_label": test_labels,
            f"{exp_name}_pred": test_preds
        })
        test_predictions_dict[exp_name] = df_preds
        
        # Plot confusion matrix
        plot_confusion_matrix(test_labels, test_preds, class_names, f"{config['paths']['figures_dir']}/{exp_name}_cm.png", title=f"{exp_name} Confusion Matrix")
        
        if exp_name == "Multimodal (Dropout)":
            out_dir = Path(config['paths']['output_dir'])
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(best_model_state, out_dir / "best_model.pth")
            print(f"Saved best multimodal model to {out_dir / 'best_model.pth'}")
            
            # Missing Modality Inference Check
            print("\n--- Missing Modality Inference ---")
            _, f1_text_only, _, _, _ = eval_epoch(model, test_loader, criterion, device, missing_modality='image')
            print(f"Multimodal Model evaluating with Missing Images - Macro F1: {f1_text_only:.4f}")
            
            _, f1_image_only, _, _, _ = eval_epoch(model, test_loader, criterion, device, missing_modality='text')
            print(f"Multimodal Model evaluating with Missing Text - Macro F1: {f1_image_only:.4f}")

    # Run Ablation
    run_experiment("Text-only", missing_modality_train='image', use_modality_dropout=False)
    run_experiment("Image-only", missing_modality_train='text', use_modality_dropout=False)
    run_experiment("Multimodal", missing_modality_train=None, use_modality_dropout=False)
    run_experiment("Multimodal (Dropout)", missing_modality_train=None, use_modality_dropout=True)
    
    # 3. Compile Results
    generate_comparison_report(results_dict, f"{config['paths']['reports_dir']}/phase10_multimodal_comparison.csv")
    
    # 4. Error Analysis
    df_combined = test_predictions_dict["Text-only"].copy()
    df_combined = df_combined.rename(columns={"Text-only_pred": "text_pred"})
    df_combined = df_combined.merge(test_predictions_dict["Image-only"].rename(columns={"Image-only_pred": "image_pred"}), on=["tweet_id", "true_label"])
    df_combined = df_combined.merge(test_predictions_dict["Multimodal (Dropout)"].rename(columns={"Multimodal (Dropout)_pred": "multi_pred"}), on=["tweet_id", "true_label"])
    
    err_md = analyze_errors(df_combined, f"{config['paths']['reports_dir']}/phase10_error_analysis.csv", f"{config['paths']['reports_dir']}/phase10_error_analysis.md")
    print("\n" + err_md)
    
    # 5. Final Report string
    report_str = f"""# Phase 10 Multimodal Experiment Report

## 1. Research Question
Does multimodal fusion of social-media text and disaster imagery improve damage-severity classification compared with the image-only baseline?

## 2. Dataset & Pairing
- Total paired samples: {len(df)}
- Data splits: Train ({len(df_train)}), Dev ({len(df_dev)}), Test ({len(df_test)})
- Modalities present: 100% of samples contain valid text and images.

## 3. Results Overview

| Model | Test Accuracy | Test Macro F1 | Test Weighted F1 | Params |
|---|---|---|---|---|
| Text-only | {results_dict['Text-only']['accuracy']:.4f} | {results_dict['Text-only']['macro_f1']:.4f} | {results_dict['Text-only']['weighted_f1']:.4f} | {results_dict['Text-only']['parameters']} |
| Image-only | {results_dict['Image-only']['accuracy']:.4f} | {results_dict['Image-only']['macro_f1']:.4f} | {results_dict['Image-only']['weighted_f1']:.4f} | {results_dict['Image-only']['parameters']} |
| Multimodal | {results_dict['Multimodal']['accuracy']:.4f} | {results_dict['Multimodal']['macro_f1']:.4f} | {results_dict['Multimodal']['weighted_f1']:.4f} | {results_dict['Multimodal']['parameters']} |
| Multimodal (Dropout) | {results_dict['Multimodal (Dropout)']['accuracy']:.4f} | {results_dict['Multimodal (Dropout)']['macro_f1']:.4f} | {results_dict['Multimodal (Dropout)']['weighted_f1']:.4f} | {results_dict['Multimodal (Dropout)']['parameters']} |

## 4. Academic Decision Rule
Wait for execution.

"""
    with open(f"{config['paths']['reports_dir']}/phase10_multimodal_experiment.md", "w") as f:
        f.write(report_str)

    print("\nPHASE 10 COMPLETE\n\nSTOP.")

if __name__ == "__main__":
    main()
