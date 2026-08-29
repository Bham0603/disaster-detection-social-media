import pandas as pd
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.image.transforms import get_eval_transforms
from src.multimodal.dataset import MultimodalDataset
from src.multimodal.fusion_model import MultimodalFusionModel
from src.multimodal.train_multimodal import eval_epoch
from src.multimodal.error_analysis import analyze_errors

def main():
    with open("configs/multimodal.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    df = pd.read_csv(config['paths']['manifest'])
    df_test = df[df['split'] == 'test']
    
    tokenizer = AutoTokenizer.from_pretrained(config['model']['text_encoder'])
    eval_transform = get_eval_transforms(image_size=224)
    test_ds = MultimodalDataset(df_test, tokenizer, eval_transform)
    test_loader = DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)
    
    model = MultimodalFusionModel(
        text_model_name=config['model']['text_encoder'],
        image_pretrained_path=None, # no need to load efficientnet weights, we will load the full checkpoint
        text_dim=config['model']['text_embedding_dim'],
        image_dim=config['model']['image_embedding_dim'],
        projection_dim=config['model']['projection_dim'],
        fusion_hidden_dim=config['model']['fusion_hidden_dim'],
        num_classes=config['model']['num_classes']
    ).to(device)
    
    checkpoint_path = f"{config['paths']['output_dir']}/best_model.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    criterion = nn.CrossEntropyLoss()
    
    # 1. Multi Pred
    _, _, test_labels, multi_preds, test_ids = eval_epoch(model, test_loader, criterion, device, missing_modality=None)
    
    # 2. Text Pred (missing image)
    _, _, _, text_preds, _ = eval_epoch(model, test_loader, criterion, device, missing_modality='image')
    
    # 3. Image Pred (missing text)
    _, _, _, image_preds, _ = eval_epoch(model, test_loader, criterion, device, missing_modality='text')
    
    # Build dataframe directly from aligned lists!
    # Convert numpy int64/32 to int so they match nicely
    df_combined = pd.DataFrame({
        "tweet_id": [int(i) for i in test_ids],
        "true_label": [int(l) for l in test_labels],
        "text_pred": [int(p) for p in text_preds],
        "image_pred": [int(p) for p in image_preds],
        "multi_pred": [int(p) for p in multi_preds]
    })
    
    err_md = analyze_errors(df_combined, f"{config['paths']['reports_dir']}/phase10_error_analysis.csv", f"{config['paths']['reports_dir']}/phase10_error_analysis.md")
    print(err_md)

if __name__ == "__main__":
    main()
