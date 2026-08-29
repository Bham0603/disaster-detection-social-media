import torch
import torch.nn as nn
from transformers import AutoModel
import torchvision.models as models

class TextEncoder(nn.Module):
    """
    Text encoder using DistilBERT.
    Returns the pooled representation (embedding of the [CLS] token).
    """
    def __init__(self, model_name="distilbert-base-uncased", freeze=True):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
                
    def forward(self, input_ids, attention_mask):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # DistilBERT doesn't have a built-in pooler like BERT.
        # The conventional way is to take the hidden state of the [CLS] token (first token).
        hidden_state = outputs.last_hidden_state
        pooled_output = hidden_state[:, 0]  # [batch_size, hidden_size]
        return pooled_output

class ImageEncoder(nn.Module):
    """
    Image encoder using EfficientNet-B0.
    Returns the pooled feature vector before the final classification head.
    """
    def __init__(self, pretrained_path=None, freeze=True):
        super().__init__()
        # Load torchvision model
        self.model = models.efficientnet_b0(weights=None)
        
        if pretrained_path:
            # We trained this model in Phase 9B with a 3-class classification head.
            # We need to load the state dict gracefully.
            checkpoint = torch.load(pretrained_path, map_location="cpu")
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint
            
            # We must set up the classification head to match the state dict before loading,
            # so the sizes match.
            self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, 3)
            self.model.load_state_dict(state_dict)
            
        # Remove the classification head to extract features instead of logits
        # EfficientNet-B0 features output shape: [batch, 1280, 7, 7]
        # Then avgpool: [batch, 1280, 1, 1]
        # We can just keep the features and avgpool, and flatten.
        self.features = self.model.features
        self.avgpool = self.model.avgpool
        
        # Delete the full model to save memory, as we only need features & avgpool
        del self.model
        
        if freeze:
            for param in self.features.parameters():
                param.requires_grad = False
                
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1) # [batch_size, 1280]
        return x
