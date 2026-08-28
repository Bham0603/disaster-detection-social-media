"""Tests for image transforms."""

import torch
from PIL import Image
from src.image.transforms import get_train_transforms, get_eval_transforms

def test_train_transforms():
    # Create a dummy image
    img = Image.new('RGB', (300, 300), (255, 0, 0))
    transform = get_train_transforms(image_size=224)
    tensor = transform(img)
    
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
    
def test_eval_transforms():
    img = Image.new('RGB', (150, 200), (0, 255, 0))
    transform = get_eval_transforms(image_size=224)
    tensor = transform(img)
    
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
