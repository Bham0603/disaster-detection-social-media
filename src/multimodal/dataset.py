import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

class MultimodalDataset(Dataset):
    def __init__(self, df, tokenizer, image_transform, root_dir="."):
        """
        df: pandas DataFrame containing 'text', 'image_path', and 'label_id'.
        tokenizer: HuggingFace tokenizer.
        image_transform: torchvision transform.
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.root_dir = Path(root_dir)
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Text
        text = str(row['text']) if pd.notna(row['text']) else ""
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # 2. Image
        img_path = self.root_dir / row['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
            if self.image_transform:
                pixel_values = self.image_transform(image)
        except Exception:
            # Fallback to zero tensor if image fails to load
            pixel_values = torch.zeros((3, 224, 224))
            
        # 3. Label
        label = torch.tensor(row['label_id'], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'pixel_values': pixel_values,
            'label': label,
            'tweet_id': row['tweet_id']
        }
