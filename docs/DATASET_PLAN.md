# Dataset Plan — AI-Based Disaster Detection from Social Media

## Candidate Datasets

### 1. CrisisBench (v1.0) — ⭐ Recommended Primary Dataset

| Attribute | Details |
|---|---|
| **Full name** | CrisisBench: Benchmarking Crisis-related Social Media Datasets for Humanitarian Information Processing |
| **Source** | Qatar Computing Research Institute (QCRI) / CrisisNLP |
| **URL** | https://crisisnlp.qcri.org/crisis_datasets_benchmarks.html |
| **Hugging Face** | `QCRI/CrisisBench-all-lang` |
| **Direct download** | https://crisisnlp.qcri.org/data/crisis_datasets_benchmarks/crisis_datasets_benchmarks_v1.0.tar.gz |
| **GitHub** | https://github.com/firojalam/crisis_datasets_benchmarks |
| **Publication** | Alam et al. (2021), ICWSM |
| **Size** | ~166K tweets (informativeness task); ~141K tweets (humanitarian task) |
| **Format** | TSV files with pre-defined train/dev/test splits |
| **Data content** | Tweet text + labels (tweet IDs may also be provided) |
| **License** | Research use; dataset aggregates publicly shared crisis data |

**Labels — Informativeness task (binary)**:
- Informative
- Not informative

**Labels — Humanitarian task (multi-class)**:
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

**Why CrisisBench?**:
1. **Largest consolidated benchmark**: Aggregates eight existing crisis datasets
   (CrisisLex26, CrisisLex6, CrisisNLP, SWDM2013, ISCRAM13, DRD, DSM, CrisisMMD,
   AIDR) with unified labels and deduplicated entries.
2. **Standard splits**: Pre-defined train/dev/test splits enable fair comparison
   with published results.
3. **Dual tasks**: Covers both informativeness (binary) and humanitarian category
   (multi-class) classification — directly matching our project objectives.
4. **Manageable size**: ~166K tweets can be loaded entirely in memory on 16 GB RAM.
5. **Includes CrisisMMD data**: Enables seamless transition to multimodal analysis
   in Phase 9–10 using the same label schema.
6. **Published baselines**: Paper provides BERT/RoBERTa baselines for comparison.

---

### 2. CrisisMMD (v2.0) — Supplementary (Multimodal Phases)

| Attribute | Details |
|---|---|
| **Full name** | CrisisMMD: Multimodal Twitter Datasets from Natural Disasters |
| **Source** | QCRI / CrisisNLP |
| **URL** | https://crisisnlp.qcri.org/crisismmd |
| **Hugging Face** | `QCRI/CrisisMMD` |
| **Publication** | Alam, Ofli, & Imran (2018), ICWSM |
| **Size** | ~16K tweets + ~18K images |
| **Disaster events** | 7 events in 2017 (Hurricane Harvey, Irma, Maria; Mexico earthquake; California wildfires; Sri Lanka floods; Iraq-Iran earthquake) |
| **Format** | TSV annotations + image files |

**Labels**:
- **Informativeness**: Informative / Not informative
- **Humanitarian categories**: Affected individuals, Infrastructure and utility damage,
  Injured or dead people, Missing or found people, Rescue/volunteering/donation effort,
  Vehicle damage, Other relevant information, Not humanitarian
- **Damage severity** (images): Severe damage, Mild damage, Little or no damage

**Role in this project**: Used starting from Phase 9 (Image Analysis) and Phase 10
(Multimodal Fusion). Text labels are compatible with CrisisBench since CrisisBench
already incorporates CrisisMMD text data.

---

### 3. HumAID — Alternative / Supplementary

| Attribute | Details |
|---|---|
| **Full name** | Human-Annotated Disaster Incidents Data |
| **Source** | QCRI / CrisisNLP |
| **URL** | https://crisisnlp.qcri.org/humaid_dataset.html |
| **Publication** | Alam et al. (2021), ICWSM |
| **Size** | ~77K labeled tweets from 19 disaster events (2016–2019) |
| **Format** | Tweet IDs + labels (requires Twitter API hydration for full text) |

**Note**: HumAID distributes tweet IDs rather than full text (Twitter ToS
compliance). Hydration requires Twitter API access and many tweets may no longer
be available. This makes HumAID less reliable as a primary dataset. However, its
humanitarian labels overlap with CrisisBench. Already partially incorporated into
CrisisBench.

---

## Recommended Primary Dataset

> **CrisisBench (v1.0)** is the recommended primary dataset for this project.

### Justification

1. **Coverage**: The largest consolidated crisis-tweet benchmark available.
2. **Label quality**: Unified label schema from expert annotations across multiple
   original datasets.
3. **Reproducibility**: Standard train/dev/test splits and published baselines.
4. **Hardware fit**: ~166K short text samples load easily in 16 GB RAM. No large
   image downloads needed for initial phases.
5. **Task alignment**: Informativeness and humanitarian tasks directly map to
   our project objectives (disaster detection, humanitarian information extraction).
6. **Multimodal pathway**: Since CrisisBench includes CrisisMMD text data, we can
   later add CrisisMMD images without label-compatibility issues.

### Limitations

1. **English-centric**: While CrisisBench includes some multilingual data, the
   primary experiments will focus on English-language tweets.
2. **Historical data**: Events are from 2013–2019. Model generalization to current
   events is not guaranteed (but this is true of all crisis datasets).
3. **No disaster-type label**: CrisisBench labels are informativeness and
   humanitarian category — not disaster type. Disaster-type classification may
   require deriving labels from event metadata or using a separate dataset.
4. **Twitter-specific**: Text characteristics (abbreviations, hashtags, @mentions)
   are platform-specific. Models may not generalize to other platforms without
   adaptation.

## Expected Preprocessing (Phase 2–3)

1. Load TSV files from CrisisBench download
2. Verify text content availability (full text vs. tweet IDs)
3. Handle missing values and encoding issues
4. Unify label names across the aggregated sub-datasets
5. Social-media text cleaning (URLs, mentions, emojis, special characters)
6. Create standardized train/dev/test DataFrames
7. Save processed data in Parquet format for efficient loading

## Storage Estimates

| Dataset | Raw Size | Processed Size (est.) |
|---|---|---|
| CrisisBench text | ~50–80 MB | ~30–50 MB |
| CrisisMMD text | ~5 MB | ~3 MB |
| CrisisMMD images | ~1.5 GB | ~1.5 GB (Phase 9+) |

All text data fits comfortably on the development machine. Image data download
is deferred to Phase 9.

## Data Sources and Verification

All dataset information was verified against:
- Official CrisisNLP website: https://crisisnlp.qcri.org/
- Published ICWSM papers (Alam et al., 2018; 2021)
- Hugging Face dataset cards
- GitHub repositories with experiment code

Dataset statistics cited in this document come from the published papers and
official documentation. Exact counts will be verified during Phase 2 when the
data is actually downloaded and inspected.
