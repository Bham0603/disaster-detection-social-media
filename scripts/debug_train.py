import sys
import os
from pathlib import Path
sys.path.append(str(Path.cwd()))
import torch
import src.image.train_image_model as tr

print("Starting debug...")
print(f"CUDA available: {torch.cuda.is_available()}")

try:
    print("Calling train()...")
    tr.train()
    print("Done train()")
except Exception as e:
    print(f"Exception: {e}")
