"""Pipeline runner for Phase 9 Image Analysis."""

import subprocess
import sys
import os
from pathlib import Path
import yaml
import json
import pandas as pd

def run_step(name, script_path):
    print(f"\n{'='*60}")
    print(f" Executing: {name}")
    print(f"{'='*60}")
    
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd())
        subprocess.run([sys.executable, script_path], env=env, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Pipeline failed at {name}.")
        sys.exit(1)

def generate_academic_report():
    print("Generating Academic Report...")
    report = []
    report.append("# Phase 9: Image Damage Severity Classification Experiment\n")
    report.append("## 1. Objective")
    report.append("Build an image-only disaster damage classification system using the official CrisisMMD dataset for three classes: `little_or_no_damage`, `mild_damage`, and `severe_damage`.\n")
    
    # Read manifest stats
    try:
        manifest = pd.read_csv("data/processed/phase9_image_manifest.csv")
        total_images = len(manifest)
        train_count = len(manifest[manifest['split']=='train'])
        val_count = len(manifest[manifest['split']=='dev'])
        test_count = len(manifest[manifest['split']=='test'])
        
        report.append("## 2. Dataset Configuration")
        report.append("- **Source**: QCRI/CrisisMMD (Hugging Face `damage` configuration)")
        report.append(f"- **Total Dataset Size**: {total_images} images")
        report.append(f"- **Train**: {train_count}")
        report.append(f"- **Validation**: {val_count}")
        report.append(f"- **Test**: {test_count}")
        
        class_dist = manifest['label'].value_counts().to_dict()
        report.append("\n**Class Distribution**:")
        for cls, count in class_dist.items():
            report.append(f"- {cls}: {count}")
    except Exception as e:
        report.append(f"\n*Could not load manifest for stats: {e}*")
        
    report.append("\n## 3. Model Architecture")
    try:
        with open("configs/image_model.yaml", "r") as f:
            config = yaml.safe_load(f)
        report.append(f"- **Backbone**: {config['model_name']} (Pretrained: {config['pretrained']})")
        report.append("- **Batch Size**: 32")
        report.append(f"- **Learning Rate**: {config['learning_rate']}")
        report.append(f"- **Class Weighting Applied**: {config['use_class_weights']}")
    except Exception:
        pass
        
    report.append("\n## 4. Test Results")
    try:
        with open("outputs/models/image_damage_best/classification_report.txt", "r") as f:
            clf_report = f.read()
        report.append("```text")
        report.append(clf_report)
        report.append("```")
    except Exception:
        pass
        
    report.append("\n## 5. Error Analysis Summary")
    try:
        with open("outputs/reports/phase9_error_analysis.md", "r", encoding="utf-8") as f:
            err_content = f.read()
        report.append(err_content)
    except Exception:
        pass
        
    report.append("\n## 6. Limitations")
    report.append("1. **Data Constraints**: The 4GB VRAM constraint required a lightweight model (MobileNetV3) and a small batch size, preventing the use of large Vision Transformers.")
    report.append("2. **Label Nuance**: Determining damage severity from a single crop can be highly subjective.")
    
    report.append("\n## 7. Next Step")
    report.append("Proceed to Phase 10: Multimodal Fusion, where text and image representations will be combined.")
    
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "phase9_image_experiment.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
        
    print(f"Report saved to {report_path}")

def main():
    # 1. Verification & Acquisition
    run_step("Dataset Verification & Download", "scripts/verify_crisismmd_images.py")
    
    # 2. Manifest
    run_step("Build Image Manifest", "src/image/build_manifest.py")
    
    # 3. EDA Notebook
    run_step("Image EDA", "scripts/generate_eda_notebook.py")
    
    # 4. Training
    run_step("Model Training", "src/image/train_image_model.py")
    
    # 5. Error Analysis
    run_step("Error Analysis", "src/image/image_error_analysis.py")
    
    # 6. Report
    generate_academic_report()
    
    print("\n" + "="*50)
    print("PHASE 9 COMPLETE")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
