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

> **Phase 1 — Project Foundation** (Active)
>
> Setting up directory structure, documentation, environment, and dataset plan.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Data | Hugging Face Datasets, Pandas, NumPy |
| Classical ML | Scikit-learn |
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

## Dataset Plan

**Primary dataset**: CrisisBench (v1.0) — a consolidated benchmark of ~166K tweets
aggregating eight crisis-related datasets with unified labels for informativeness and
humanitarian classification.

**Supplementary dataset**: CrisisMMD (v2.0) — ~18K multimodal tweet–image pairs from
seven 2017 disasters, annotated for informativeness, humanitarian categories, and
damage severity. Used in later phases for image analysis and multimodal fusion.

See [DATASET_PLAN.md](docs/DATASET_PLAN.md) for full details.

## Planned Phases

| Phase | Description | Status |
|---|---|---|
| 1 | Project Foundation | ✅ Active |
| 2 | Dataset Acquisition & EDA | ⬜ Pending |
| 3 | Text Preprocessing | ⬜ Pending |
| 4 | Classical ML Baseline | ⬜ Pending |
| 5 | Transformer-based Disaster Detection | ⬜ Pending |
| 6 | Disaster Type & Humanitarian Classification | ⬜ Pending |
| 7 | Severity/Urgency Analysis | ⬜ Pending |
| 8 | Location Extraction | ⬜ Pending |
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
