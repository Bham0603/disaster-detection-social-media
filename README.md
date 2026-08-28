# AI-Based Disaster Detection and Situational Awareness from Social Media

## Problem Statement

During natural disasters, social media platforms become critical channels for real-time
information sharing. Affected populations post about damage, urgent needs, and safety
status — often faster than official channels can respond. However, the sheer volume and
noise of social-media data makes it extremely difficult for emergency responders to
identify actionable crisis information in time.

This project builds an AI system that automatically analyzes social-media posts to
detect disasters, classify their type, extract humanitarian information, estimate
severity, and identify affected locations — providing situational awareness to support
disaster response.

## Motivation

- **Timeliness**: Social media often provides the earliest reports of disaster events.
- **Volume**: Manual monitoring of thousands of posts per minute is infeasible.
- **Actionability**: Emergency responders need structured, prioritized information —
  not raw tweet streams.
- **Academic contribution**: Combining classical ML, transformer-based NLP, and
  multimodal analysis in a reproducible, modular pipeline addresses real research
  challenges in crisis informatics.

## Objectives

1. **Disaster Detection** — Determine whether a social-media post is disaster-related.
2. **Disaster Type Classification** — Classify the disaster type (flood, earthquake,
   wildfire, hurricane/cyclone, landslide, other).
3. **Humanitarian Information Extraction** — Identify crisis-relevant categories
   (infrastructure damage, injured/dead, rescue efforts, urgent needs, etc.).
4. **Severity/Urgency Estimation** — Assess the severity or urgency conveyed in posts.
5. **Location Extraction** — Extract geographic references from post text.
6. **Image Analysis** — Analyze disaster-related images for damage assessment.
7. **Incident Clustering** — Group related posts into coherent incident clusters.
8. **Live Data Ingestion** — Process recent/live social-media data via APIs.
9. **Monitoring Dashboard** — Display results through an interactive dashboard.

## Current Development Phase

> **Phase 4 — Classical NLP Baseline Models** (Completed)
>
> Successfully engineered sparse TF-IDF (unigram + bigram) feature pipeline and trained **Logistic Regression** and **Linear SVM** baselines on CrisisBench informativeness classification (156,899 samples).
> - **Best Baseline:** Logistic Regression — **85.74% Accuracy**, **0.8536 Macro F1**, **0.8583 Weighted F1**, **0.9315 ROC-AUC** (Test Set, N=31,095).
> - **Linear SVM:** **84.93% Accuracy**, **0.8448 Macro F1**, **0.8500 Weighted F1**, **0.9227 ROC-AUC**.
> - **Efficiency:** Total training duration < 2.5s on CPU.

## Classical Baseline Performance Summary (Test Split, N=31,095)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC-AUC | CPU Train Time |
|---|---|---|---|---|---|---|---|
| **Logistic Regression (Best)** | **85.74%** | **0.8505** | **0.8590** | **0.8536** | **0.8583** | **0.9315** | 0.41s |
| **Linear SVM (LinearSVC)** | 84.93% | 0.8421 | 0.8487 | 0.8448 | 0.8500 | 0.9227 | 1.95s |

See [baseline_report.md](outputs/reports/baseline_report.md) and [error_analysis.md](outputs/reports/error_analysis.md) for full empirical analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Data | Hugging Face Datasets, Pandas, NumPy |
| Classical ML | Scikit-learn, Joblib |
| Visualization | Matplotlib, Seaborn |
| Notebooks | Jupyter |
| Dashboard | Streamlit (Phase 12) |
| API | FastAPI (Phase 13) |
| Database | SQLite (Phase 12+) |
| Version Control | Git / GitHub |

## Hardware Assumptions

This project is designed to run on a consumer-grade development machine:

| Component | Specification |
|---|---|
| OS | Windows 11 Home |
| CPU | Intel Core i5-11400H |
| GPU | NVIDIA RTX 3050 (4 GB VRAM) |
| RAM | 16 GB |
| Storage | Micron 2400 NVMe SSD |

All model training and inference pipelines are designed to fit within 4 GB VRAM.
Mixed-precision training (FP16) and small batch sizes are used where appropriate.
No cloud GPU is required for standard experiments.

## Primary Dataset (Empirical Statistics)

**Primary dataset**: [CrisisBench (v1.0)](docs/DATASET_SOURCES.md) (Alam et al., ICWSM 2021)

- **Informativeness Task (Binary)**: 156,899 samples
  - `informative`: 94,046 (59.94%)
  - `not_informative`: 62,853 (40.06%)
  - Splits: Train (109,796 / 70.0%), Dev (16,008 / 10.2%), Test (31,095 / 19.8%)
- **Humanitarian Task (11 Classes)**: 87,557 samples
  - `not_humanitarian`: 51,635 (58.97%)
  - Minority critical classes: `missing_and_found_people` (531 / 0.61%), `displaced_and_evacuations` (511 / 0.58%)
  - Splits: Train (61,235 / 69.9%), Dev (8,957 / 10.2%), Test (17,365 / 19.8%)
- **Unique Events**: 61 disaster events
- **Text Profile**: Mean length = 106.2 characters (15.7 words); max = 4,153 characters.
- **Completeness**: 0 empty texts (0.00% missing values across all columns).

See [DATASET_SOURCES.md](docs/DATASET_SOURCES.md) and [dataset_report.md](outputs/reports/dataset_report.md) for complete analysis.

## Planned Phases

| Phase | Description | Status |
|---|---|---|
| 1 | Project Foundation | ✅ Complete |
| 2 | Dataset Acquisition & EDA | ✅ Complete |
| 3 | Text Preprocessing Pipeline | ✅ Complete |
| 4 | Classical ML Baseline | ✅ Complete |
| 5 | Transformer-based Disaster Detection | ⬜ Pending |
| 6 | Disaster Type & Humanitarian Classification | ⬜ Pending |
| 7 | Severity/Urgency Analysis | ✅ Complete |
| 8 | Location Extraction | ✅ Complete |
| 9 | Image Analysis | ⬜ Pending |
| 10 | Multimodal Fusion | ⬜ Pending |
| 11 | Incident Clustering | ⬜ Pending |
| 12 | Dashboard | ⬜ Pending |
| 13 | Social-Media/API Ingestion | ⬜ Pending |
| 14 | Evaluation & Experiments | ⬜ Pending |
| 15 | Final Documentation & Deployment | ⬜ Pending |

See [PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for detailed phase descriptions.

## Project Structure

```
disaster_detection_social_media/
│
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
├── .env.example               # Template for environment variables
│
├── configs/                   # Configuration files (YAML/JSON)
├── data/                      # Data directory (not committed)
│   ├── raw/                   # Original, unmodified datasets
│   ├── processed/             # Cleaned, transformed data
│   ├── interim/               # Intermediate processing artifacts
│   └── external/              # Third-party reference data
│
├── notebooks/                 # Jupyter notebooks for EDA and experiments
├── src/                       # Source code
│   ├── data/                  # Data loading and dataset utilities
│   ├── preprocessing/         # Text and image preprocessing
│   ├── features/              # Feature extraction and engineering
│   ├── models/                # Model definitions and training
│   ├── evaluation/            # Metrics, evaluation, and reporting
│   ├── utils/                 # Shared utilities
│   └── visualization/         # Plotting and visualization helpers
│
├── scripts/                   # Standalone scripts
├── tests/                     # Unit and integration tests
├── outputs/                   # Generated outputs (not committed)
│   ├── figures/               # Plots and visualizations
│   ├── models/                # Saved model weights / checkpoints
│   └── reports/               # Generated reports
│
├── docs/                      # Project documentation
└── app/                       # Dashboard and API (later phases)
    └── placeholder/
```

## Getting Started

See [DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md) for setup instructions.

## License

This project is developed for academic purposes as a B.Tech minor project.
Dataset usage is subject to the respective dataset licenses (see DATASET_PLAN.md).

## References

- Alam, F., Ofli, F., & Imran, M. (2018). *CrisisMMD: Multimodal Twitter Datasets
  from Natural Disasters.* ICWSM.
- Alam, F., Qazi, U., Imran, M., & Ofli, F. (2021). *HumAID: Human-Annotated
  Disaster Incidents Data from Twitter with Deep Learning Benchmarks.* ICWSM.
- Alam, F., et al. (2021). *CrisisBench: Benchmarking Crisis-related Social Media
  Datasets for Humanitarian Information Processing.* ICWSM.
