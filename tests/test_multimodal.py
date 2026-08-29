import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer
from src.multimodal.dataset import MultimodalDataset
from src.multimodal.encoders import TextEncoder, ImageEncoder
from src.multimodal.fusion_model import MultimodalFusionModel
from src.evaluation.multimodal_metrics import compute_multimodal_metrics
import numpy as np
from PIL import Image

@pytest.fixture
def dummy_data():
    return pd.DataFrame({
        "text": ["this is a disaster", "no damage here", "severe destruction"],
        "image_path": ["dummy1.jpg", "dummy2.jpg", "dummy3.jpg"],
        "label_id": [2, 0, 2],
        "tweet_id": ["1", "2", "3"]
    })

def test_text_encoder():
    encoder = TextEncoder(model_name="distilbert-base-uncased", freeze=True)
    input_ids = torch.randint(0, 1000, (2, 10))
    attention_mask = torch.ones((2, 10))
    output = encoder(input_ids, attention_mask)
    assert output.shape == (2, 768)

def test_image_encoder():
    encoder = ImageEncoder(freeze=True)
    pixel_values = torch.randn(2, 3, 224, 224)
    output = encoder(pixel_values)
    assert output.shape == (2, 1280)

def test_fusion_model():
    model = MultimodalFusionModel(freeze_text=True, freeze_image=True)
    input_ids = torch.randint(0, 1000, (2, 10))
    attention_mask = torch.ones((2, 10))
    pixel_values = torch.randn(2, 3, 224, 224)
    
    # Normal forward
    logits = model(input_ids, attention_mask, pixel_values)
    assert logits.shape == (2, 3)
    
    # Missing text
    text_mask = torch.tensor([False, False])
    logits_missing_text = model(input_ids, attention_mask, pixel_values, text_mask=text_mask)
    assert logits_missing_text.shape == (2, 3)

def test_multimodal_metrics():
    y_true = [0, 1, 2, 0, 1]
    y_pred = [0, 1, 1, 0, 1]
    metrics = compute_multimodal_metrics(y_true, y_pred, ["little", "mild", "severe"])
    assert metrics["accuracy"] == 0.8
    assert "macro_f1" in metrics
