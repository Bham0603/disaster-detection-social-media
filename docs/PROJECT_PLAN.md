# Project Plan — AI-Based Disaster Detection from Social Media

## Overview

This document describes all planned development phases. Each phase builds
incrementally on the previous one. No phase should be started until the
preceding phase is complete and verified.

---

## Phase 1 — Project Foundation

**Goal**: Set up the project skeleton, documentation, environment, and dataset plan.

**Deliverables**:
- Directory structure
- README.md, PROJECT_PLAN.md, ARCHITECTURE.md, DATASET_PLAN.md, DEVELOPMENT_GUIDE.md
- requirements.txt, .gitignore, .env.example
- Environment verification script (`scripts/check_environment.py`)
- Minimal test suite (`tests/test_environment.py`)
- Git repository initialized

**Status**: ✅ Complete

---

## Phase 2 — Dataset Acquisition and Exploratory Data Analysis

**Goal**: Download, load, and thoroughly explore the primary dataset.

**Deliverables**:
- Automated downloader: `src/data/download_dataset.py`
- Schema-validated loader: `src/data/load_dataset.py`
- Reusable EDA script: `src/data/eda.py`
- Interactive Jupyter notebook: `notebooks/02_eda.ipynb`
- Empirical report: `outputs/reports/dataset_report.md`
- Dataset source documentation: `docs/DATASET_SOURCES.md`
- 12 high-resolution figures in `outputs/figures/`
- Verified unit test suite in `tests/test_dataset.py`

**Key Findings**:
- **Dataset:** CrisisBench v1.0 (156,899 informativeness samples; 87,557 humanitarian samples)
- **Completeness:** 0 empty texts, 0 missing values across all columns.
- **Informativeness Balance:** 59.94% informative / 40.06% not informative.
- **Humanitarian Imbalance:** Severe 101:1 ratio between majority (`not_humanitarian` 58.97%) and minority classes (`displaced_and_evacuations` 0.58%, `missing_and_found_people` 0.61%).
- **Social Artifacts:** 43.7% URLs, 36.9% @mentions, 37.0% hashtags, 16.2% character elongations.

**Status**: ✅ Complete

---

## Phase 3 — Text Preprocessing

**Goal**: Build a robust, reusable text preprocessing pipeline for social-media text.

**Deliverables**:
- Preprocessing policy specification: `docs/PREPROCESSING_POLICY.md`
- Preprocessing configuration: `configs/preprocessing.yaml`
- Modular cleaner module: `src/preprocessing/text_cleaner.py`
- Batch dataset processor: `src/preprocessing/process_dataset.py`
- Quality assurance validation: `src/preprocessing/validate_processed.py`
- Preprocessing analysis notebook: `notebooks/03_preprocessing_analysis.ipynb`
- Empirical report: `outputs/reports/preprocessing_report.md`
- Unit and dataset test suites: `tests/test_text_cleaner.py`, `tests/test_processed_dataset.py`

**Status**: ✅ Complete

---

## Phase 4 — Classical ML Baseline

**Goal**: Establish baseline performance using traditional ML models.

**Deliverables**:
- Feature engineering pipeline: `src/features/tfidf_features.py`
- Dataset split loader: `src/features/load_ml_data.py`
- Model training modules: `src/models/train_logistic_regression.py`, `src/models/train_linear_svm.py`
- Evaluation & error analysis: `src/evaluation/classification_metrics.py`, `src/evaluation/error_analysis.py`
- End-to-end runner: `scripts/run_baseline.py`
- Configuration: `configs/baseline.yaml`
- Test suites: `tests/test_tfidf_features.py`, `tests/test_baseline_models.py`, `tests/test_evaluation.py`
- Empirical reports & plots: `outputs/reports/baseline_report.md`, `outputs/reports/error_analysis.md`, `outputs/figures/confusion_matrix_logistic_regression.png`, `outputs/figures/confusion_matrix_linear_svm.png`

**Empirical Results (Test Set, N=31,095)**:
- **Logistic Regression (Best Baseline):** Accuracy = **85.74%**, Macro F1 = **0.8536**, Weighted F1 = **0.8583**, ROC-AUC = **0.9315**
- **Linear SVM (LinearSVC):** Accuracy = **84.93%**, Macro F1 = **0.8448**, Weighted F1 = **0.8500**, ROC-AUC = **0.9227**
- **Training Time:** < 2.5s total CPU training time.

**Status**: ✅ Complete

---

## Phase 5 — Transformer-Based Disaster Detection

**Goal**: Train a transformer model for binary disaster detection (informative vs. not).

**Tasks**:
- Select a lightweight pre-trained model (e.g., `distilbert-base-uncased` or
  `bert-base-uncased` if VRAM permits)
- Implement a training script with Hugging Face Trainer
- Configure for 4 GB VRAM: small batch size (8–16), gradient accumulation,
  FP16 mixed precision
- Train/validate/test splits
- Evaluate: accuracy, precision, recall, F1, confusion matrix, ROC-AUC
- Compare against Phase 4 baselines
- Save trained model and training logs

**Hardware considerations**:
- Batch size ≤ 16 (likely 8)
- Max sequence length: 128 tokens (tweets are short)
- Mixed-precision training via `accelerate`
- Monitor GPU memory usage

---

## Phase 6 — Disaster Type and Humanitarian Classification

**Goal**: Extend the transformer model to multi-class classification tasks.

**Tasks**:
- Fine-tune for disaster-type classification (flood, earthquake, wildfire, etc.)
- Fine-tune for humanitarian category classification
- Experiment with multi-task learning (shared encoder, task-specific heads)
- Evaluate per-class performance; address class imbalance
- Compare single-task vs. multi-task performance

---

## Phase 7 — Severity / Urgency Analysis

**Goal**: Estimate severity or urgency from post text.

**Tasks**:
- Define severity scale (if not in dataset labels, derive from humanitarian
  categories or annotate a subset)
- Train a severity classifier or regressor
- Evaluate severity predictions
- Explore keyword/rule-based urgency heuristics as a complement

---

## Phase 8 — Location Extraction

**Goal**: Extract geographic information from post text.

**Deliverables**:
- NER module (`src/location/ner_extractor.py`) using `dslim/bert-base-NER`
- Offline gazetteer validation and geocoding (`src/location/gazetteer.py`, `src/location/geocoder.py`)
- Full extraction pipeline runner (`scripts/run_location_extraction.py`)
- Extracted results and analysis report (`outputs/reports/phase8_location_report.md`)
- Analysis notebook (`notebooks/08_location_analysis.ipynb`)

**Status**: ✅ Complete

---

## Phase 9: Image Analysis [COMPLETED]
- **Goal**: Implement disaster image classification for damage severity using CrisisMMD.
- **Approach**: Fine-tune a lightweight CNN (e.g., MobileNetV3) for damage severity.
- Tasks: informativeness, damage severity (from CrisisMMD annotations)
- Evaluate image-only classification performance
- Handle 4 GB VRAM constraint with small batch sizes and image resizing

---

## Phase 10 — Multimodal Fusion

**Goal**: Combine text and image analysis for improved predictions.

**Tasks**:
- Design a multimodal architecture (e.g., late fusion: concatenate text and
  image embeddings before a classification head)
- Train on CrisisMMD multimodal data
- Compare multimodal vs. text-only vs. image-only performance
- Document fusion strategy and results

---

## Phase 11 — Incident Clustering

**Goal**: Group related posts into coherent disaster incidents.

**Tasks**:
- Generate text embeddings using the trained transformer
- Cluster embeddings (e.g., DBSCAN, HDBSCAN, or agglomerative clustering)
- Evaluate cluster quality (silhouette score, manual inspection)
- Temporal clustering: group posts by time window + content similarity
- Produce incident summaries per cluster

---

## Phase 12 — Dashboard

**Goal**: Build an interactive monitoring dashboard.

**Tasks**:
- Streamlit-based dashboard
- SQLite backend for storing processed results
- Views: recent posts, disaster type distribution, severity heatmap,
  location map, incident clusters
- Real-time or batch-refresh modes
- User can input custom text for live classification

---

### Phase 13: Live Social-Media Ingestion ✅ Complete

**Objective:** Add continuous real-time data ingestion pipelines, connect them to the AI modules, and store aggregated incident updates.

- [x] Create provider adapters (X, Bluesky API).
- [x] Standardize data models (Pydantic).
- [x] Implement robust deduplication hashing.
- [x] Wrap existing machine learning models into a `LiveProcessor`.
- [x] Implement `IncidentAssigner` (Semantic matching, Thresholds, Updates).
- [x] Create SQLite persistence layer for incidents.
- [x] Implement Poller scheduling and runner scripts.
- [x] Integrate SQLite backend into Streamlit dashboard.
- [x] Test provider logic and simulation scripts.

---

### Phase 14: Evaluation & Experiments ⬜ Pending

**Goal**: Comprehensive evaluation and ablation studies.

**Tasks**:
- Consolidate all evaluation results across phases
- Ablation studies: preprocessing variants, model sizes, fusion strategies
- Cross-dataset generalization (train on CrisisBench, test on held-out events)
- Explainability: attention visualization, LIME/SHAP for classical models
- Statistical significance tests where appropriate
- Generate final comparison tables and figures

---

## Phase 15 — Final Documentation and Deployment

**Goal**: Polish documentation, package the system, and prepare for submission.

**Tasks**:
- Final README with complete instructions
- Project report (academic format)
- Architecture diagrams
- Reproducibility checklist
- Docker packaging (optional)
- Demo video / screenshots
- Final Git cleanup (tags, changelog)

---

## Decision Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-08-28 | CrisisBench as primary dataset | Largest consolidated crisis benchmark (~166K tweets); unified labels; standard splits; includes CrisisMMD data for multimodal extension |
| 2026-08-28 | Target RTX 3050 4GB VRAM | Hardware constraint of development machine; drives model and batch-size choices |
| 2026-08-28 | Phase-by-phase incremental development | Ensures each component is verified before building the next; reduces integration risk |
