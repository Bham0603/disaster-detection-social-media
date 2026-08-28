"""Verifies and acquires the QCRI/CrisisMMD image dataset (damage split)."""

import os
from pathlib import Path
from datasets import load_dataset
import pandas as pd
from PIL import Image

def main():
    print("=================================================================")
    print(" PHASE 9: DATASET VERIFICATION & ACQUISITION ")
    print("=================================================================")
    
    # 1. Load the dataset directly from HF
    print("Downloading/Loading QCRI/CrisisMMD (damage split) from Hugging Face...")
    try:
        ds = load_dataset("QCRI/CrisisMMD", "damage")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    splits = ds.keys()
    print(f"\nAvailable splits: {list(splits)}")
    
    # Target directory for raw images
    raw_dir = Path("data/raw/crisismmd_images")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Report container
    report_lines = [
        "# Phase 9: Image Dataset Verification Report",
        "",
        "## 1. Overview",
        "- **Dataset**: `QCRI/CrisisMMD` (Configuration: `damage`)",
        "- **Source**: Official Hugging Face Hub release",
        ""
    ]
    
    # Analysis structures
    stats = {}
    all_data = []
    
    for split_name in splits:
        print(f"\nProcessing split: {split_name}")
        split_data = ds[split_name]
        
        # We need to save the images because Hugging Face datasets loads them into memory/cache 
        # but we want raw files available offline in `data/raw/crisismmd_images/`
        
        split_stats = {
            "total_records": len(split_data),
            "images_saved": 0,
            "corrupted_or_missing": 0,
            "classes": {},
            "events": {}
        }
        
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from huggingface_hub import hf_hub_download
        import shutil
        import threading
        
        # Prepare tasks
        tasks = []
        for item in split_data:
            image_id = item['image_id']
            tweet_id = item['tweet_id']
            event = item['event_name']
            label = item['label']
            image_path = item['image_path']
            label_str = split_data.features['label'].int2str(label)
            
            safe_event = event.replace(" ", "_").replace("/", "_")
            filename = f"{safe_event}_{image_id}.jpg"
            save_path = raw_dir / filename
            
            tasks.append({
                'item': item, 'image_id': image_id, 'tweet_id': tweet_id,
                'event': event, 'label_str': label_str, 'image_path': image_path,
                'save_path': save_path, 'filename': filename
            })
            
        def process_image(task):
            try:
                if not task['save_path'].exists():
                    cached_path = hf_hub_download(repo_id="QCRI/CrisisMMD", repo_type="dataset", filename=task['image_path'])
                    shutil.copy(cached_path, task['save_path'])
                    
                with Image.open(task['save_path']) as verify_img:
                    width, height = verify_img.size
                
                return {
                    'success': True,
                    'split': split_name,
                    'tweet_id': task['tweet_id'],
                    'image_id': task['image_id'],
                    'event_name': task['event'],
                    'label_str': task['label_str'],
                    'width': width,
                    'height': height,
                    'filename': task['filename']
                }
            except Exception as e:
                return {'success': False, 'image_id': task['image_id'], 'error': str(e)}

        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(process_image, t) for t in tasks]
            for i, future in enumerate(as_completed(futures)):
                res = future.result()
                if res['success']:
                    split_stats['images_saved'] += 1
                    all_data.append({
                        "split": res['split'],
                        "tweet_id": res['tweet_id'],
                        "image_id": res['image_id'],
                        "event_name": res['event_name'],
                        "label": res['label_str'],
                        "width": res['width'],
                        "height": res['height'],
                        "filename": res['filename']
                    })
                    split_stats['classes'][res['label_str']] = split_stats['classes'].get(res['label_str'], 0) + 1
                    split_stats['events'][res['event_name']] = split_stats['events'].get(res['event_name'], 0) + 1
                else:
                    print(f"Warning: Failed to process image {res['image_id']}: {res['error']}")
                    split_stats['corrupted_or_missing'] += 1
                
                if (i + 1) % 500 == 0:
                    print(f"  ... processed {i + 1}/{len(tasks)}")
                
        stats[split_name] = split_stats
        print(f"Completed {split_name}: Saved {split_stats['images_saved']} images.")
        
    df = pd.DataFrame(all_data)
    
    # 2. Add stats to report
    report_lines.append("## 2. Splits and Counts")
    for split_name, s_stat in stats.items():
        report_lines.append(f"### Split: {split_name}")
        report_lines.append(f"- **Total Records**: {s_stat['total_records']}")
        report_lines.append(f"- **Images Successfully Saved**: {s_stat['images_saved']}")
        report_lines.append(f"- **Corrupted/Missing**: {s_stat['corrupted_or_missing']}")
        report_lines.append("- **Class Distribution**:")
        for cls, count in s_stat['classes'].items():
            report_lines.append(f"  - `{cls}`: {count}")
        report_lines.append("")
        
    # 3. Data Leakage & Duplicates Check
    report_lines.append("## 3. Data Integrity & Leakage Check")
    if df.empty:
        report_lines.append("- **Warning**: No images were successfully processed, cannot check for duplicates.")
    else:
        dup_images = df[df.duplicated(subset=['image_id'], keep=False)]
        dup_tweets = df[df.duplicated(subset=['tweet_id'], keep=False)]
        
        report_lines.append(f"- **Duplicate Image IDs**: {dup_images['image_id'].nunique()} unique IDs appear multiple times.")
        report_lines.append(f"- **Duplicate Tweet IDs**: {dup_tweets['tweet_id'].nunique()} unique IDs appear multiple times.")
        
        # Check if duplicates cross splits
        cross_split_images = 0
        for img_id, group in dup_images.groupby('image_id'):
            if len(group['split'].unique()) > 1:
                cross_split_images += 1
                
        cross_split_tweets = 0
        for twt_id, group in dup_tweets.groupby('tweet_id'):
            if len(group['split'].unique()) > 1:
                cross_split_tweets += 1
                
        report_lines.append(f"- **Image IDs appearing in multiple splits (Data Leakage!)**: {cross_split_images}")
        report_lines.append(f"- **Tweet IDs appearing in multiple splits (Data Leakage!)**: {cross_split_tweets}")
    
    report_lines.append("\n*Note: If data leakage exists in the official splits, we report it but maintain the official benchmark splits for comparability as requested.*")
    
    # Save Report
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "phase9_image_dataset_verification.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    
    print(f"\nVerification report saved to {report_path}")
    print("Images saved to data/raw/crisismmd_images/")
    
if __name__ == "__main__":
    main()
