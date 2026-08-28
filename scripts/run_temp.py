import sys
from pathlib import Path
sys.path.append(str(Path.cwd()))
import src.image.train_image_model as tr
import traceback
try:
    tr.train()
except Exception as e:
    print(f"ERROR OCCURRED: {e}")
    traceback.print_exc()
