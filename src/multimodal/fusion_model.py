import torch
import torch.nn as nn
from .encoders import TextEncoder, ImageEncoder

class MultimodalFusionModel(nn.Module):
    """
    Multimodal feature-level fusion model.
    Projects both text and image embeddings to a common dimension, concatenates them,
    and classifies the fused representation.
    Supports modality dropout during training for regularization.
    """
    def __init__(
        self,
        text_model_name="distilbert-base-uncased",
        image_pretrained_path=None,
        text_dim=768,
        image_dim=1280,
        projection_dim=256,
        fusion_hidden_dim=256,
        num_classes=3,
        dropout=0.3,
        freeze_text=True,
        freeze_image=True
    ):
        super().__init__()
        
        # Encoders
        self.text_encoder = TextEncoder(model_name=text_model_name, freeze=freeze_text)
        self.image_encoder = ImageEncoder(pretrained_path=image_pretrained_path, freeze=freeze_image)
        
        # Projections
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU()
        )
        
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU()
        )
        
        # Fusion MLP (takes concatenated projections)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(projection_dim * 2, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_classes)
        )
        
    def forward(self, input_ids, attention_mask, pixel_values, text_mask=None, image_mask=None):
        """
        Forward pass with optional modality masking.
        
        text_mask / image_mask: boolean tensors of shape (batch_size,). 
        If False for a sample, that modality is zeroed out (simulating missing modality).
        """
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # 1. Text branch
        # if input_ids are provided and not all masked
        if input_ids is not None:
            text_features = self.text_encoder(input_ids, attention_mask)
            text_proj = self.text_proj(text_features)
        else:
            text_proj = torch.zeros((batch_size, self.text_proj[0].out_features), device=device)
            
        if text_mask is not None:
            text_proj = text_proj * text_mask.unsqueeze(1).float()
            
        # 2. Image branch
        if pixel_values is not None:
            image_features = self.image_encoder(pixel_values)
            image_proj = self.image_proj(image_features)
        else:
            image_proj = torch.zeros((batch_size, self.image_proj[0].out_features), device=device)
            
        if image_mask is not None:
            image_proj = image_proj * image_mask.unsqueeze(1).float()
            
        # 3. Fusion
        fused = torch.cat([text_proj, image_proj], dim=1)
        logits = self.fusion_mlp(fused)
        
        return logits
