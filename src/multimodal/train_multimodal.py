import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import f1_score

def train_epoch(model, loader, optimizer, criterion, scaler, device, grad_accum_steps=1, mod_dropout_prob=0.0):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    optimizer.zero_grad()
    
    for i, batch in enumerate(tqdm(loader, desc="Training")):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['label'].to(device)
        
        # Modality Dropout Implementation
        batch_size = input_ids.size(0)
        
        # Determine masks for modality dropout (False means dropped)
        text_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        image_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        
        if mod_dropout_prob > 0.0:
            rand_vals = torch.rand(batch_size, device=device)
            # drop text if rand < prob
            drop_text_idx = rand_vals < mod_dropout_prob
            # drop image if prob <= rand < 2*prob
            drop_image_idx = (rand_vals >= mod_dropout_prob) & (rand_vals < 2 * mod_dropout_prob)
            
            text_mask[drop_text_idx] = False
            image_mask[drop_image_idx] = False
            # If rand >= 2*prob, keep both
        
        with autocast():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                text_mask=text_mask,
                image_mask=image_mask
            )
            loss = criterion(logits, labels)
            loss = loss / grad_accum_steps
            
        scaler.scale(loss).backward()
        
        if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        running_loss += loss.item() * grad_accum_steps
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
    epoch_loss = running_loss / len(loader)
    epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return epoch_loss, epoch_f1

def eval_epoch(model, loader, criterion, device, missing_modality=None):
    """
    missing_modality: 'text' or 'image' or None
    If 'text', forces text_mask to be False for all samples.
    """
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_tweet_ids = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Eval ({missing_modality if missing_modality else 'Both'})"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['label'].to(device)
            tweet_ids = batch['tweet_id']
            
            batch_size = input_ids.size(0)
            text_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            image_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            
            if missing_modality == 'text':
                text_mask.fill_(False)
            elif missing_modality == 'image':
                image_mask.fill_(False)
                
            with autocast():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    text_mask=text_mask,
                    image_mask=image_mask
                )
                loss = criterion(logits, labels)
                
            running_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_tweet_ids.extend(tweet_ids)
            
    epoch_loss = running_loss / len(loader)
    epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return epoch_loss, epoch_f1, all_labels, all_preds, all_tweet_ids
