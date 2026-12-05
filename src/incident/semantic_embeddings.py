import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

class SemanticEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2", device="cpu"):
        try:
            self.model = SentenceTransformer(
                model_name, device=device, local_files_only=True
            )
        except Exception:
            self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

    def encode(self, texts, batch_size=32, show_progress_bar=True):
        """
        Computes the L2-normalized embeddings for a list of texts.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True # Crucial for cosine similarity
        )
        return embeddings

def get_or_create_embeddings(texts, cache_path, model_name="all-MiniLM-L6-v2", device="cpu"):
    """
    Computes or loads semantic embeddings from disk.
    """
    cache_file = Path(cache_path)
    if cache_file.exists():
        print(f"Loading cached embeddings from {cache_path}")
        embeddings = np.load(cache_file)
        if len(embeddings) == len(texts):
            return embeddings
        else:
            print("Cache size mismatch. Recomputing embeddings...")
            
    print(f"Computing embeddings using {model_name}...")
    embedder = SemanticEmbedder(model_name, device)
    embeddings = embedder.encode(texts)
    
    # Cache to disk
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, embeddings)
    print(f"Saved embeddings to {cache_path}")
    
    return embeddings
