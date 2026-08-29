import os
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from PIL import Image

def main():
    print("Starting Multimodal Pair Verification (Phase 10)...")
    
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
            text = item.get('tweet_text', "")
            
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
            
            has_text = text is not None and isinstance(text, str) and len(text.strip()) > 0

            manifest_records.append({
                "image_id": image_id,
                "tweet_id": tweet_id,
                "event_name": event,
                "image_path": str(image_path).replace("\\", "/"),
                "text": text,
                "label": label_str,
                "label_id": label_id,
                "split": split_name,
                "width": width,
                "height": height,
                "file_size": file_size,
                "file_exists": file_exists,
                "image_valid": image_valid,
                "has_text": has_text,
                "has_both": image_valid and has_text
            })

    df = pd.DataFrame(manifest_records)
    
    # Analyze
    total_samples = len(df)
    valid_text = df['has_text'].sum()
    valid_image = df['image_valid'].sum()
    has_both = df['has_both'].sum()
    dup_tweet_ids = df.duplicated(subset=['tweet_id']).sum()
    dup_image_ids = df.duplicated(subset=['image_id']).sum()
    missing_images = (~df['image_valid']).sum()
    missing_texts = (~df['has_text']).sum()
    
    # Split integrity: checking if same tweet_id appears across different splits
    tweet_splits = df.groupby('tweet_id')['split'].nunique()
    tweets_across_splits = (tweet_splits > 1).sum()

    image_splits = df.groupby('image_id')['split'].nunique()
    images_across_splits = (image_splits > 1).sum()
    
    print("\n--- RESULTS ---")
    print(f"Total samples: {total_samples}")
    print(f"Valid text: {valid_text}")
    print(f"Valid image: {valid_image}")
    print(f"Both valid: {has_both}")
    print(f"Duplicate tweet IDs: {dup_tweet_ids}")
    print(f"Duplicate image IDs: {dup_image_ids}")
    print(f"Missing/Invalid images: {missing_images}")
    print(f"Missing text: {missing_texts}")
    print(f"Tweets spanning multiple splits (leakage): {tweets_across_splits}")
    print(f"Images spanning multiple splits (leakage): {images_across_splits}")
    
    # Generate Report
    report_md = f"""# Phase 10: Multimodal Pairing Verification

## Dataset Integrity Summary
- **Total image samples**: {total_samples}
- **Samples with valid text**: {valid_text}
- **Samples with valid images**: {valid_image}
- **Samples with both modalities**: {has_both}

## Missing Modalities
- **Missing/invalid image files**: {missing_images}
- **Missing/empty text**: {missing_texts}

## Duplicates and Leakage
- **Duplicate tweet IDs**: {dup_tweet_ids}
- **Duplicate image IDs**: {dup_image_ids}
- **Tweets appearing in multiple splits**: {tweets_across_splits}
- **Images appearing in multiple splits**: {images_across_splits}

## Actionable Conclusions
- Data leakage across splits: {'Yes (needs fixing)' if (tweets_across_splits > 0 or images_across_splits > 0) else 'No (safe to proceed)'}
- Multimodal modeling is viable as {has_both} samples have both modalities.
"""
    
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "phase10_pairing_verification.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
        
    # Save the multimodal manifest
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "phase10_multimodal_manifest.csv", index=False)
    
    print(f"\nReport written to {report_path}")
    print(f"Manifest written to {processed_dir / 'phase10_multimodal_manifest.csv'}")

if __name__ == "__main__":
    main()
