"""Tests for image model forward pass."""

import torch
from src.image.train_image_model import get_model

def test_model_forward_pass():
    # Use small batch for test
    dummy_input = torch.randn(2, 3, 224, 224)
    model = get_model(model_name="mobilenet_v3_small", pretrained=False, num_classes=3)
    
    # Model should output (batch_size, num_classes)
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
        
    assert output.shape == (2, 3)
