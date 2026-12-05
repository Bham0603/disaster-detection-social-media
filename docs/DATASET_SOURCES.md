# Dataset Sources — AI-Based Disaster Detection from Social Media

## Primary Dataset: CrisisBench (v1.0)

| Attribute | Details |
|---|---|
| **Full name** | CrisisBench: Benchmarking Crisis-related Social Media Datasets for Humanitarian Information Processing |
| **Version** | 1.0 |
| **Authors** | Firoj Alam, Hassan Sajjad, Muhammad Imran, Ferda Ofli |
| **Institution** | Qatar Computing Research Institute (QCRI), HBKU |
| **Publication** | ICWSM 2021 |
| **Paper URL** | https://ojs.aaai.org/index.php/ICWSM/article/view/18115 |
| **Official website** | https://crisisnlp.qcri.org/crisis_datasets_benchmarks.html |
| **Download URL** | https://crisisnlp.qcri.org/data/crisis_datasets_benchmarks/crisis_datasets_benchmarks_v1.0.tar.gz |
| **GitHub** | https://github.com/firojalam/crisis_datasets_benchmarks |
| **Hugging Face** | https://huggingface.co/datasets/QCRI/CrisisBench-all-lang |
| **License** | CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0) |
| **Modalities** | Text (tweet content) |
| **Language** | Primarily English; some multilingual data available |
| **Approximate size** | ~166K tweets (informativeness task), ~141K (humanitarian task) |
| **Format** | TSV (tab-separated values) |

### Available Labels

**Task 1 — Informativeness (binary)**:
- Informative
- Not informative

**Task 2 — Humanitarian categories (multi-class)**:
- Affected individuals
- Caution and advice
- Displaced people and evacuations
- Donation and volunteering
- Infrastructure and utility damage
- Injured or dead people
- Missing or found people
- Not humanitarian
- Other relevant information
- Requests or urgent needs
- Sympathy and support

### Columns / Fields

| Column | Description |
|---|---|
| `id` | Twitter tweet ID |
| `event` | Name of the disaster event |
| `source` | Original dataset source (CrisisLex, CrisisNLP, AIDR, etc.) |
| `text` | Full tweet text content |
| `lang` | Language tag |
| `lang_conf` | Language detection confidence (NA if from Twitter metadata) |
| `class_label` | Assigned label for the classification task |

### Aggregated Source Datasets

CrisisBench consolidates data from eight source datasets:

1. **CrisisLex26** — 26 crisis events (Olteanu et al., 2015)
2. **CrisisLex6** — 6 crisis events (Olteanu et al., 2014)
3. **CrisisNLP** — Multiple crisis events (Imran et al., 2016)
4. **SWDM2013** — (Imran et al., 2013)
5. **ISCRAM13** — (Imran et al., 2013)
6. **Disaster Response Data (DRD)** — Crowdsourced disaster data
7. **Disasters on Social Media (DSM)** — Crowdsourced via CrowdFlower
8. **CrisisMMD** — Multimodal disaster data (Alam et al., 2018)
9. **AIDR** — Artificial Intelligence for Disaster Response

### Directory Structure (after extraction)

```
crisis_datasets_benchmarks_v1.0/
├── data/
│   ├── all_data_en/                  # Combined English data
│   │   ├── humanitarian/             # Humanitarian task
│   │   │   ├── train.tsv
│   │   │   ├── dev.tsv
│   │   │   └── test.tsv
│   │   └── informativeness/          # Informativeness task
│   │       ├── train.tsv
│   │       ├── dev.tsv
│   │       └── test.tsv
│   ├── individual_data_en/           # Per-source dataset files
│   ├── event_aware_en/               # Data with event-type tags
│   ├── data_split_all_lang/          # All-language splits
│   ├── initial_filtering/            # Deduplicated combined data
│   └── class_label_mapped/           # Label-mapped data
├── models/                           # Pre-trained model configs
├── results/                          # Published experiment results
└── README.md
```

### Known Limitations

1. **No disaster-type labels**: Labels are informativeness/humanitarian — not disaster type
2. **English-centric**: Primary experiments focus on English subsets
3. **Historical events**: Data from 2013–2019
4. **Twitter-specific**: Social-media-specific language patterns
5. **Some tweets may be unavailable**: Original tweets may have been deleted
6. **CC BY-NC-SA license**: Non-commercial use only

### Access Method

- **Primary Mirror (Verified Active)**: `QCRI/CrisisBench-all-lang` on Hugging Face (`https://huggingface.co/datasets/QCRI/CrisisBench-all-lang`, `CC BY-NC-SA 4.0`). Use `python scripts/prepare_historical_data.py` to reproducibly download and build `outputs/historical_incidents.csv`.
- **Legacy CrisisNLP Archive**: `crisisnlp.qcri.org` direct tarball (`src/data/download_dataset.py`). Note that `crisisnlp.qcri.org` DNS resolution may be unavailable; prefer the Hugging Face mirror when automating fresh setups.

---

## Supplementary Dataset: CrisisMMD (v2.0)

| Attribute | Details |
|---|---|
| **Full name** | CrisisMMD: Multimodal Twitter Datasets from Natural Disasters |
| **Version** | 2.0 |
| **Authors** | Firoj Alam, Ferda Ofli, Muhammad Imran |
| **Publication** | ICWSM 2018 |
| **Official website** | https://crisisnlp.qcri.org/crisismmd |
| **Hugging Face** | https://huggingface.co/datasets/QCRI/CrisisMMD |
| **License** | CC BY-NC-SA 4.0 |
| **Modalities** | Text + Images |
| **Size** | ~16K tweets, ~18K images |
| **Events** | 7 major natural disasters (2017) |

### Disaster Events
- Hurricane Harvey
- Hurricane Irma
- Hurricane Maria
- Mexico earthquake
- Iraq-Iran earthquake
- Sri Lanka floods
- California wildfires

### Labels
- Informativeness (binary)
- Humanitarian categories (8 classes)
- Damage severity (3 levels: severe, mild, little/none)

### Role in This Project
Used from Phase 9 onwards for image analysis and multimodal fusion.
Text labels are compatible with CrisisBench.

---

## Alternative Dataset: HumAID

| Attribute | Details |
|---|---|
| **Full name** | Human-Annotated Disaster Incidents Data |
| **Authors** | Firoj Alam, Umair Qazi, Muhammad Imran, Ferda Ofli |
| **Publication** | ICWSM 2021 |
| **Official website** | https://crisisnlp.qcri.org/humaid_dataset.html |
| **License** | Research use |
| **Size** | ~77K labeled tweets from 19 events (2016–2019) |
| **Access** | Tweet IDs only — requires Twitter API hydration |

### Why Not Primary
- Distributed as tweet IDs, not full text
- Requires Twitter/X API access for hydration
- Many original tweets may be deleted/unavailable
- Already partially incorporated into CrisisBench

---

## Source Verification

All information in this document was verified against:
- Official CrisisNLP website (https://crisisnlp.qcri.org/)
- Published ICWSM papers
- Hugging Face dataset cards (QCRI/CrisisBench-all-lang)
- GitHub repository (firojalam/crisis_datasets_benchmarks)

Last verified: 2026-08-28
