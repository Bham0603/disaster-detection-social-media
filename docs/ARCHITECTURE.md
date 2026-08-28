# Architecture — AI-Based Disaster Detection from Social Media

## High-Level System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION LAYER                        │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────────┐ │
│  │  CrisisBench  │  │  CrisisMMD   │  │  Live Social Media APIs   │ │
│  │  (Text)       │  │  (Text+Image)│  │  (Twitter/X, RSS, etc.)   │ │
│  └──────┬───────┘  └──────┬───────┘  └─────────────┬─────────────┘ │
│         │                  │                        │               │
└─────────┼──────────────────┼────────────────────────┼───────────────┘
          │                  │                        │
          ▼                  ▼                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      PREPROCESSING LAYER                            │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  Text Preprocessing   │  │  Image Preprocessing               │  │
│  │  - URL removal        │  │  - Resize                          │  │
│  │  - Mention handling   │  │  - Normalize                       │  │
│  │  - Emoji handling     │  │  - Augment (train only)            │  │
│  │  - Tokenization       │  │                                    │  │
│  └──────────┬───────────┘  └───────────────┬────────────────────┘  │
│             │                               │                       │
└─────────────┼───────────────────────────────┼───────────────────────┘
              │                               │
              ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      FEATURE EXTRACTION LAYER                       │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  Text Features        │  │  Image Features                    │  │
│  │  - TF-IDF (baseline)  │  │  - CNN embeddings                  │  │
│  │  - Transformer embeds │  │  - ViT embeddings                  │  │
│  │  - NER (locations)    │  │                                    │  │
│  └──────────┬───────────┘  └───────────────┬────────────────────┘  │
│             │                               │                       │
└─────────────┼───────────────────────────────┼───────────────────────┘
              │                               │
              ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        CLASSIFICATION LAYER                         │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                     Task-Specific Heads                        │ │
│  │                                                                │ │
│  │  ┌──────────────┐ ┌──────────┐ ┌──────────┐ ┌─────────────┐  │ │
│  │  │ Disaster     │ │ Disaster │ │ Humanit. │ │ Severity /  │  │ │
│  │  │ Detection    │ │ Type     │ │ Category │ │ Urgency     │  │ │
│  │  │ (binary)     │ │ (multi)  │ │ (multi)  │ │ (ordinal)   │  │ │
│  │  └──────────────┘ └──────────┘ └──────────┘ └─────────────┘  │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │  Classical ML Baselines (Logistic Regression, SVM, RF, NB)    │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │  Multimodal Fusion (late fusion of text + image embeddings)   │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      POST-PROCESSING LAYER                          │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  Location Extraction  │  │  Incident Clustering               │  │
│  │  (NER + Geocoding)    │  │  (Embedding-based clustering)      │  │
│  └──────────┬───────────┘  └───────────────┬────────────────────┘  │
│             │                               │                       │
└─────────────┼───────────────────────────────┼───────────────────────┘
              │                               │
              ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       STORAGE & OUTPUT LAYER                        │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  SQLite Database      │  │  Output Files                      │  │
│  │  (structured results) │  │  (reports, figures, exports)       │  │
│  └──────────┬───────────┘  └───────────────┬────────────────────┘  │
│             │                               │                       │
└─────────────┼───────────────────────────────┼───────────────────────┘
              │                               │
              ▼                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       PRESENTATION LAYER                            │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  Streamlit Dashboard  │  │  FastAPI Endpoint                  │  │
│  │  - Real-time monitor  │  │  - POST /classify                  │  │
│  │  - Severity heatmap   │  │  - GET /incidents                  │  │
│  │  - Location map       │  │  - Batch processing                │  │
│  │  - Incident timeline  │  │                                    │  │
│  └──────────────────────┘  └────────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Details

### Data Ingestion
- **Offline**: Load from CrisisBench (TSV/CSV via Hugging Face) and CrisisMMD
- **Online** (future): Twitter/X API stream or periodic fetch

### Preprocessing
- **Text**: Configurable pipeline (URL removal, mention normalization, emoji
  handling, tokenization). Shared across all text-based tasks.
- **Image**: Standard vision preprocessing (resize, normalize, augment).

### Feature Extraction
- **Classical**: TF-IDF vectors for baseline ML models
- **Neural text**: Transformer encoder (e.g., DistilBERT) producing [CLS]
  embeddings
- **Neural image**: CNN or ViT backbone producing image embeddings

### Classification
- Multiple task-specific classification heads sharing a common encoder
- Classical ML models as baselines for comparison
- Multimodal fusion: concatenation of text + image embeddings → shared classifier

### Post-Processing
- **NER**: `dslim/bert-base-NER` (Hugging Face) for extracting LOC entities.
- **Geocoding**: `geonamescache` for offline country/city validation and bounding/coordinate heuristics.
- **Clustering**: DBSCAN/HDBSCAN on text embeddings, optionally combined with
  temporal features

### Storage
- **SQLite**: Lightweight relational store for classified results, suitable for
  dashboard queries
- **Files**: Model checkpoints, evaluation reports, figures

### Presentation
- **Streamlit**: Interactive dashboard for monitoring and exploration
- **FastAPI**: Programmatic access for batch and real-time classification

## Model Architecture (Transformer)

```
                    Input Text (Tweet)
                          │
                          ▼
                ┌───────────────────┐
                │   Tokenizer       │
                │   (AutoTokenizer) │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │   Transformer     │
                │   Encoder         │
                │   (DistilBERT /   │
                │    BERT-base)     │
                └─────────┬─────────┘
                          │
                     [CLS] token
                     embedding
                          │
                ┌─────────┼─────────┐
                │         │         │
                ▼         ▼         ▼
          ┌──────────┐ ┌──────┐ ┌──────────┐
          │ Disaster │ │ Type │ │ Humanit. │
          │ Head     │ │ Head │ │ Head     │
          │ (binary) │ │(6-cl)│ │ (8-cl)  │
          └──────────┘ └──────┘ └──────────┘
```

## Data Flow (Inference)

```
Social Media Post
       │
       ▼
 ┌─────────────┐     ┌──────────────┐     ┌────────────────┐
 │ Preprocess   │────▶│ Classify     │────▶│ Post-process   │
 │ (text+image) │     │ (all tasks)  │     │ (NER, cluster) │
 └─────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   ▼
                                           ┌───────────────┐
                                           │ Store & Display│
                                           │ (SQLite + UI)  │
                                           └───────────────┘
```

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Primary language | Python | Standard for ML/NLP; rich ecosystem |
| DL framework | PyTorch | Flexible; strong HF integration |
| Transformer | DistilBERT (default) | 66M params; fits in 4GB VRAM; good performance |
| Classical ML | Scikit-learn | Industry-standard; fast experimentation |
| Database | SQLite | Zero-config; sufficient for single-machine dashboard |
| Dashboard | Streamlit | Fast to build; Python-native; good for prototypes |
| API | FastAPI | Async; fast; auto-documented; Python-native |
| Config format | YAML | Human-readable; supports nested config |
| Multimodal fusion | Late fusion | Simpler; allows independent text/image models; easier debugging |

## Hardware Constraints and Mitigations

| Constraint | Mitigation |
|---|---|
| 4 GB VRAM | DistilBERT (< 300 MB); batch size 8; FP16 mixed precision |
| 16 GB RAM | Lazy data loading; chunked processing for large datasets |
| No cloud GPU | All experiments designed for local execution |
| SSD storage | Fast data I/O; no spinning-disk bottleneck |
