import pandas as pd
import torch
import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Import logic from previous phases
from src.severity.signal_extractor import SignalExtractor
from src.severity.rule_engine import SeverityEngine
from src.severity.urgency_engine import UrgencyEngine
from src.location.ner_extractor import LocationNER
from src.location.location_normalizer import LocationNormalizer
from src.location.gazetteer import Gazetteer
from src.location.geocoder import OfflineGeocoder
from src.incident.incident_schema import PostInput

def load_text_model(model_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model

def predict_batch(texts, tokenizer, model, device, id2label):
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        confs, preds = torch.max(probs, dim=1)
    
    return [id2label[p.item()] for p in preds], confs.cpu().numpy()

def build_inputs(config_path="configs/incident_clustering.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building incident inputs on device: {device}")
    
    # Load dataset
    df = pd.read_csv(config['paths']['base_data'], sep='\t')
    # Filter to informative only if labels exist (since it's a test set, we have true labels, but let's just process all or use prediction)
    # Actually, the user asked to cluster the 'informative' subset. Since we want a realistic pipeline, we should use the predicted informativeness!
    
    # 1. Initialize models
    print("Loading Phase 5 & 6 models...")
    info_tokenizer, info_model = load_text_model("outputs/models/transformer_best", device)
    hum_tokenizer, hum_model = load_text_model("outputs/models/humanitarian_transformer_best", device)
    
    info_id2label = {int(k): v for k, v in info_model.config.id2label.items()}
    hum_id2label = {int(k): v for k, v in hum_model.config.id2label.items()}
    
    # 2. Initialize Phase 7 & 8 tools
    print("Loading Phase 7 & 8 tools...")
    signal_extractor = SignalExtractor()
    severity_engine = SeverityEngine()
    urgency_engine = UrgencyEngine()
    
    ner = LocationNER(model_name="dslim/bert-base-NER")
    normalizer = LocationNormalizer()
    gazetteer = Gazetteer()
    geocoder = OfflineGeocoder()
    
    batch_size = 64
    texts = df['text_processed'].fillna("").tolist()
    raw_texts = df['text_raw'].fillna("").tolist()
    ids = df['id'].astype(str).tolist()
    events = df['event'].tolist() if 'event' in df.columns else [None]*len(df)
    
    records = []
    
    print(f"Processing {len(df)} posts in batches of {batch_size}...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        batch_raws = raw_texts[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        batch_events = events[i:i+batch_size]
        
        # Informativeness
        info_preds, info_confs = predict_batch(batch_texts, info_tokenizer, info_model, device, info_id2label)
        
        # Humanitarian
        hum_preds, hum_confs = predict_batch(batch_texts, hum_tokenizer, hum_model, device, hum_id2label)
        
        for j in range(len(batch_texts)):
            text = batch_texts[j]
            raw = batch_raws[j]
            
            # Skip uninformative posts to save processing down the line
            if info_preds[j] == "not_informative":
                continue
                
            # Phase 7: Severity & Urgency
            signals = signal_extractor.extract_signals(
                text, 
                info_pred=info_preds[j], 
                info_conf=float(info_confs[j]), 
                hum_pred=hum_preds[j], 
                hum_conf=float(hum_confs[j])
            )
            sev_score, sev_lvl, _ = severity_engine.calculate_severity(signals)
            urg_score, urg_lvl, _ = urgency_engine.calculate_urgency(signals)
            
            # Phase 8: Location
            raw_locs = ner.extract_locations(raw)
            norm_locs = normalizer.normalize_locations(raw_locs)
            
            extracted_locs = [ent['text'] for ent in norm_locs]
            primary_loc = None
            lat, lon = None, None
            
            if norm_locs:
                geo_result = geocoder.geocode(norm_locs[0]['location_normalized'])
                if geo_result.get("geocoding_status") in ["resolved_city", "resolved_country"]:
                    primary_loc = norm_locs[0]['location_normalized']
                    lat = geo_result.get("latitude")
                    lon = geo_result.get("longitude")
            
            record = PostInput(
                id=batch_ids[j],
                text=raw,
                processed_text=text,
                event=batch_events[j],
                informativeness_prediction=info_preds[j],
                informativeness_confidence=float(info_confs[j]),
                humanitarian_category=hum_preds[j],
                severity_score=sev_score,
                urgency_score=urg_score,
                extracted_locations=extracted_locs,
                primary_location=primary_loc,
                latitude=lat,
                longitude=lon
            )
            records.append(record)
            
    print(f"Retained {len(records)} informative posts for clustering.")
    
    # Save to CSV
    out_path = Path(config['paths']['unified_inputs'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    out_df = pd.DataFrame([r.__dict__ for r in records])
    out_df.to_csv(out_path, index=False)
    print(f"Saved unified inputs to {out_path}")
    
    return out_df

if __name__ == "__main__":
    build_inputs()
