import nbformat as nbf
import os
from pathlib import Path

def main():
    print("Generating notebooks/09_image_eda.ipynb...")
    nb = nbf.v4.new_notebook()
    
    nb.cells = [
        nbf.v4.new_markdown_cell("# Phase 9: Image EDA & Quality Analysis\n\nThis notebook analyzes the image sizes, distributions, and visually inspects the data."),
        nbf.v4.new_code_cell("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from pathlib import Path

# Load manifest
manifest_path = Path('../data/processed/phase9_image_manifest.csv')
df = pd.read_csv(manifest_path)
df = df[df['image_valid'] == True].copy()
df['aspect_ratio'] = df['width'] / df['height']
"""),
        nbf.v4.new_markdown_cell("## 1. Class & Event Distributions"),
        nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.countplot(data=df, x='label', order=df['label'].value_counts().index, ax=ax[0])
ax[0].set_title('Class Distribution')
ax[0].tick_params(axis='x', rotation=45)

sns.countplot(data=df, y='event_name', order=df['event_name'].value_counts().index, ax=ax[1])
ax[1].set_title('Event Distribution')

plt.tight_layout()
Path('../outputs/figures').mkdir(parents=True, exist_ok=True)
plt.savefig('../outputs/figures/phase9_distributions.png')
plt.close()
"""),
        nbf.v4.new_markdown_cell("## 2. Image Size & Aspect Ratio"),
        nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df['width'], bins=30, ax=ax[0], color='blue')
ax[0].set_title('Width Distribution')

sns.histplot(df['height'], bins=30, ax=ax[1], color='green')
ax[1].set_title('Height Distribution')

sns.histplot(df['aspect_ratio'], bins=30, ax=ax[2], color='red')
ax[2].set_title('Aspect Ratio Distribution')

plt.tight_layout()
plt.savefig('../outputs/figures/phase9_size_distributions.png')
plt.close()
"""),
        nbf.v4.new_markdown_cell("## 3. Visual Sanity Check"),
        nbf.v4.new_code_cell("""\
# Sample 3 images per class
classes = ['little_or_no_damage', 'mild_damage', 'severe_damage']
fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for i, cls in enumerate(classes):
    sample = df[df['label'] == cls].sample(3, random_state=42)
    for j, (_, row) in enumerate(sample.iterrows()):
        img_path = Path('../') / row['image_path']
        try:
            img = Image.open(img_path)
            axes[i, j].imshow(img)
            axes[i, j].set_title(f"{cls}\\n{row['event_name']}")
        except Exception as e:
            axes[i, j].set_title("Image Load Error")
        axes[i, j].axis('off')

plt.tight_layout()
plt.savefig('../outputs/figures/phase9_class_examples.png')
plt.close()
print("EDA Complete. Figures saved to outputs/figures/")
""")
    ]
    
    out_dir = Path("notebooks")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "09_image_eda.ipynb"
    
    with open(out_path, "w") as f:
        nbf.write(nb, f)
        
    print(f"Created {out_path}")
    
    # We also execute the code logic natively to ensure figures are generated
    # in the automated pipeline run.
    print("Executing EDA script logic natively to guarantee figure generation...")
    import subprocess
    script = ""
    for cell in nb.cells:
        if cell.cell_type == 'code':
            script += cell.source + "\n\n"
            
    # Replace relative paths for native execution from root
    script = script.replace("../data", "data").replace("../outputs", "outputs")
    
    with open("scripts/_temp_eda.py", "w") as f:
        f.write(script)
        
    subprocess.run(["python", "scripts/_temp_eda.py"], check=True)
    os.remove("scripts/_temp_eda.py")

if __name__ == "__main__":
    main()
