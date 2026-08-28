"""Pipeline for Phase 8 Location Extraction and Geospatial Intelligence."""

import pandas as pd
import logging
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.location.ner_extractor import LocationNER
from src.location.location_normalizer import LocationNormalizer
from src.location.gazetteer import Gazetteer
from src.location.geocoder import OfflineGeocoder
from src.location.location_error_analysis import generate_error_report

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("run_location_extraction")

def main():
    logger.info("=================================================================")
    logger.info(" PHASE 8: LOCATION EXTRACTION ")
    logger.info("=================================================================")
    
    # Load Phase 7 outputs or a fresh slice of test data
    # To be consistent and fast for this phase, we'll load the Phase 7 validation scores
    # which already has 500 rows and predictions. We will run location extraction on those.
    # Alternatively, we could run on the whole test set, but NER is slow on CPU, so let's stick to the 500.
    
    input_file = Path("outputs/reports/phase7_validation_scores.csv")
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}. Please run Phase 7 first.")
        return
        
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} posts for location extraction.")
    
    # Initialize components
    logger.info("Initializing NLP models and gazetteers...")
    ner_model = LocationNER(model_name="dslim/bert-base-NER")
    normalizer = LocationNormalizer()
    gazetteer = Gazetteer()
    geocoder = OfflineGeocoder()
    
    # Result containers
    expanded_rows = []
    
    logger.info("Extracting locations (this might take a few minutes depending on hardware)...")
    for idx, row in df.iterrows():
        text = str(row['text_processed'])
        
        # 1. Extract NER
        raw_locs = ner_model.extract_locations(text)
        
        # 2. Normalize and deduplicate
        norm_locs = normalizer.normalize_locations(raw_locs)
        
        if not norm_locs:
            # Add a single row representing the post with NO locations found
            base_row = row.to_dict()
            base_row.update({
                "location_text": None,
                "location_normalized": None,
                "location_type": None,
                "location_confidence": None,
                "country": None,
                "latitude": None,
                "longitude": None,
                "geocoding_status": "no_location_found"
            })
            expanded_rows.append(base_row)
            continue
            
        # 3 & 4. Validate, calculate confidence, and geocode each location
        for loc in norm_locs:
            conf = gazetteer.calculate_confidence(loc)
            norm_name = loc["location_normalized"]
            
            geo_res = geocoder.geocode(norm_name)
            
            base_row = row.to_dict()
            base_row.update({
                "location_text": loc["text"],
                "location_normalized": norm_name,
                "location_type": loc["type"],
                "location_confidence": round(conf, 4),
                "country": geo_res.get("country"),
                "latitude": geo_res.get("latitude"),
                "longitude": geo_res.get("longitude"),
                "geocoding_status": geo_res.get("geocoding_status")
            })
            expanded_rows.append(base_row)
            
        if idx > 0 and idx % 100 == 0:
            logger.info(f"Processed {idx} / {len(df)} posts...")
            
    # Compile output DataFrame
    out_df = pd.DataFrame(expanded_rows)
    
    # Save raw structured results
    out_dir = Path("outputs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "phase8_location_results.csv", index=False)
    logger.info("Saved structured location results.")
    
    # Generate Error Analysis and Statistics
    logger.info("Generating error analysis and statistics...")
    generate_error_report(out_df, out_dir / "phase8_location_report.md")
    
    logger.info("Phase 8 Pipeline Completed Successfully.")

if __name__ == "__main__":
    main()
