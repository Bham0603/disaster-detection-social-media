"""Builds a manifest of all available image data for Phase 9."""

import os
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from PIL import Image

def main():
    print("Building Phase 9 Image Data Manifest...")
    
    # 1. Load dataset metadata
    try:
        ds = load_dataset("QCRI/CrisisMMD", "damage")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    raw_dir = Path("data/raw/crisismmd_images")
    manifest_records = []

    for split_name in ds.keys():
        split_data = ds[split_name]
        print(f"Processing split: {split_name} ({len(split_data)} records)")
        
        for item in split_data:
            image_id = item['image_id']
            tweet_id = item['tweet_id']
            event = item['event_name']
            label_id = item['label']
            
            # Map integer label back to string
            label_str = split_data.features['label'].int2str(label_id)
            
            # Safe filename
            safe_event = event.replace(" ", "_").replace("/", "_")
            filename = f"{safe_event}_{image_id}.jpg"
            image_path = raw_dir / filename
            
            # Verification checks
            file_exists = image_path.exists()
            file_size = os.path.getsize(image_path) if file_exists else 0
            
            width = 0
            height = 0
            image_valid = False
            
            if file_exists:
                try:
                    with Image.open(image_path) as img:
                        img.verify() # check for corruption
                    with Image.open(image_path) as img:
                        width, height = img.size
                    image_valid = True
                except Exception:
                    image_valid = False
            
            manifest_records.append({
                "image_id": image_id,
                "tweet_id": tweet_id,
                "event_name": event,
                "image_path": str(image_path).replace("\\", "/"),
                "label": label_str,
                "label_id": label_id,
                "split": split_name,
                "width": width,
                "height": height,
                "file_size": file_size,
                "file_exists": file_exists,
                "image_valid": image_valid
            })

    # Save manifest
    df = pd.DataFrame(manifest_records)
    
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "phase9_image_manifest.csv"
    
    df.to_csv(manifest_path, index=False)
    
    print(f"\nManifest built successfully: {manifest_path}")
    print(f"Total records: {len(df)}")
    print(f"Valid images: {df['image_valid'].sum()}")
    print(f"Missing/Invalid images: {(~df['image_valid']).sum()}")

if __name__ == "__main__":
    main()
