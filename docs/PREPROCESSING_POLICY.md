# Text Preprocessing Policy

**Project Title:** AI-Based Disaster Detection and Situational Awareness from Social Media  
**Target Domain:** Crisis Informatics & Emergency Social Media Text  
**Primary Dataset:** CrisisBench v1.0 (156,899 Informativeness samples, 87,557 Humanitarian samples)  
**Document Version:** 1.0  
**Status:** Active Specification  

---

## 1. Executive Preprocessing Philosophy

Social media text during disasters exhibits distinct linguistic phenomena: high informality, abbreviations, platform artifacts (URLs, @mentions, #hashtags), emotional punctuation, and character elongations. In traditional NLP pipelines, aggressive cleaning (such as blanket punctuation removal, stopword stripping, and stemming) is frequently applied. 

However, in **Crisis Informatics and Situational Awareness**, such aggressive preprocessing can be catastrophic:
- **Location names** (e.g., *#Kathmandu*, *#HoustonFloods*) are often embedded within hashtags.
- **Numbers and quantities** (e.g., *"5 killed"*, *"12 trapped"*, *"shelter at 5th ave"*) provide vital operational data for casualty estimation and resource dispatch.
- **Entity mentions** and organization handles (e.g., *@RedCross*, *@FEMA*) signal credible institutional announcements.
- **Crisis keywords** (e.g., *urgent*, *flood*, *SOS*, *earthquake*) directly dictate informativeness and humanitarian classifications.
- **Emojis** (e.g., 🚨, ⚠️, 💔, 🌊) provide strong emotional and warning signals.

Therefore, our preprocessing philosophy follows the principle of **conservative, information-preserving normalization**:
1. Remove platform and encoding artifacts that introduce spurious vocabulary noise (raw URL hashes, specific username handles, HTML entities).
2. Segment and normalize embedded semantic tokens (split camelCase hashtags into intelligible natural words).
3. Normalize character elongations conservatively to control vocabulary sparsity without altering legitimate English morphology.
4. Maintain **100% preservation of raw source text** by keeping `text_raw` alongside `text_processed` in all downstream datasets.

---

## 2. Granular Cleaning Policies

The following matrix documents the exact transformation rule, rationale, and information preservation guarantee for every textual component.

```
+--------------------------+------------------------------+------------------------------+---------------------------+
| Text Component           | (A) What We Do               | (B) Why We Do It             | (C) Information Preserved |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Unicode Characters       | NFKC normalization           | Standardizes equivalent code | Yes — Normalized to       |
|                          |                              | points (e.g. full-width      | standard Unicode forms    |
|                          |                              | chars, ligature splits)      | without content loss      |
+--------------------------+------------------------------+------------------------------+---------------------------+
| HTML Entities            | Unescape entities            | Decodes web artifacts like   | Yes — Decoded into actual |
|                          | (&amp;, &lt;, &gt;, &quot;)   | &amp; into '&' and &lt; into | literal characters        |
|                          |                              | '<'                          |                           |
+--------------------------+------------------------------+------------------------------+---------------------------+
| URLs                     | Replace with token `<URL>`   | Raw URLs (e.g. bit.ly/123)   | Yes — Preserves presence  |
|                          |                              | inflate vocabulary with      | of external link signal;  |
|                          |                              | high-cardinality noise       | raw URL kept in text_raw  |
+--------------------------+------------------------------+------------------------------+---------------------------+
| @Mentions                | Replace with token `<USER>`  | Usernames create sparsity    | Yes — Preserves the       |
|                          |                              | and cause models to overfit  | conversational structure  |
|                          |                              | to specific user accounts    | & account reference flag  |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Hashtags                 | Segment camelCase/PascalCase | Hashtags contain crucial     | Yes — Words extracted     |
|                          | (#NepalEarthquake ->         | locations & disaster terms   | and usable by subword     |
|                          | 'Nepal Earthquake')          | obscured by '#' and joins    | tokenizers / TF-IDF       |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Emojis                   | Configurable: Preserve as    | Emojis convey urgent warning | Yes — Preserved directly  |
|                          | Unicode (default) or convert | signals (🚨, ⚠️) & grief     | or converted to textual   |
|                          | to text descriptors          | (💔, 😭); modern tokenizers  | descriptors               |
|                          |                              | handle UTF-8 emojis          |                           |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Repeated Characters      | Compress >= 3 repeats to 2   | Elongations ('sooo', 'helppp')| Yes — Normalizes spelling |
|                          | (e.g., 'heeeelp' -> 'heelp') | explode vocabulary; 2 keeps  | while maintaining valid   |
|                          |                              | valid words ('flood', 'look')| double-letter English     |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Punctuation              | Compress repeated punct      | Multiple '????!!!!' adds     | Yes — Semantic sentence   |
|                          | (??? -> ?) & normalize       | excessive tokens; sentence   | structure, hyphens, and   |
|                          | standard apostrophes/dashes  | punctuation is preserved     | apostrophes are retained  |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Whitespace & Line Breaks | Replace tabs/newlines with   | Standardizes sentence token  | Yes — Text flow and word  |
|                          | single space, trim borders   | separation across platforms  | boundaries are preserved  |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Numbers & Quantities     | Fully Preserved              | Casualty counts, magnitude,  | Yes — Numbers are 100%    |
|                          | (e.g. '7.8 magnitude')       | dates, street numbers are    | preserved without any     |
|                          |                              | critical disaster facts      | masking or modification   |
+--------------------------+------------------------------+------------------------------+---------------------------+
| Casing                   | Configurable: Preserved by   | Capitalization signals NER   | Yes — Casing preserved by |
|                          | default; optional lowercase  | (Kathmandu, Red Cross, FEMA) | default; configurable for |
|                          | toggle in configuration      | and urgency/shouting (HELP)  | uncased baselines         |
+--------------------------+------------------------------+------------------------------+---------------------------+
```

---

## 3. Detailed Component Specifications

### 3.1 URLs
- **Pattern:** `https?://\S+|www\.\S+`
- **Replacement:** `<URL>`
- **Rationale:** 43.7% of crisis tweets in CrisisBench contain URLs. Raw shortened URLs (`t.co/...`, `bit.ly/...`) create thousands of single-occurrence vocabulary tokens that impair generalization. Replacing them with a stable token `<URL>` preserves the presence of an external link (a strong statistical predictor of news reports and formal crisis bulletins) without token bloat.

### 3.2 User Mentions
- **Pattern:** `(?<=^|(?<=\s))@[\w_]+`
- **Replacement:** `<USER>`
- **Rationale:** 36.9% of posts contain user mentions. Normalizing `@username` to `<USER>` ensures that models learn the discourse role of addressing another entity without overfitting to individual usernames.

### 3.3 Hashtags
- **Pattern:** `#([A-Za-z0-9_]+)`
- **Strategy:** Configurable (`segment`, `keep_hash`, `strip_hash`, `replace_token`).
- **Default Strategy:** `segment`
- **Algorithm:**
  1. Capture alphanumeric hashtag body.
  2. Perform camelCase/PascalCase splitting using lookaround boundaries:
     - `([a-z])([A-Z])` $\to$ `$1 $2` (e.g., `NepalEarthquake` $\to$ `Nepal Earthquake`)
     - `([A-Z]+)([A-Z][a-z])` $\to$ `$1 $2` (e.g., `USARescue` $\to$ `USA Rescue`)
     - `([A-Za-z])([0-9])` $\to$ `$1 $2` (e.g., `Sandy2012` $\to$ `Sandy 2012`)
     - Replace underscores `_` with spaces.
- **Rationale:** 37.0% of crisis tweets contain hashtags. Deleting hashtags discards crucial locations (`#Kathmandu`, `#HoustonFloods`) and disaster types (`#wildfire`, `#tornado`). Segmenting recovers natural English words for subword tokenizers and n-gram vectorizers.

### 3.4 Emojis
- **Strategy:** Configurable (`preserve`, `demojize`, `replace_token`, `remove`).
- **Default Strategy:** `preserve`
- **Rationale:** While emojis occur in only 0.14% to 0.21% of CrisisBench posts, they carry high situational value (e.g., 🚨 for urgent warning, 🙏 for sympathy/prayer, 🌊 for tsunami/flood). Modern transformer tokenizers (e.g., RoBERTa, BERT, DeBERTa, DistilBERT) handle Unicode UTF-8 character sequences natively or map them into subword tokens. Demojization (e.g. converting `🚨` to `:police_car_light:`) is also supported via configuration for tokenizers with limited emoji vocabularies.

### 3.5 Repeated Character Elongation
- **Pattern:** `(.)\1{2,}`
- **Replacement:** `\1\1` (or `\1` depending on `max_repeats`)
- **Rationale:** 16.2% of posts exhibit emotional elongations (`heeeelp`, `sooooo`, `flooddddd`). Compressing elongations to a maximum of 2 repeats normalizes `heeeelp` $\to$ `heelp` and `sooooo` $\to$ `soo` while preserving legitimate English words that naturally contain double characters (`flood`, `feed`, `look`, `committee`).

### 3.6 Punctuation Normalization
- **Strategy:** Standardize special unicode quotes/apostrophes (`’`, `‘`, `“`, `”`) to standard ASCII (`'`, `"`); replace multiple consecutive exclamation/question marks with a single instance (`???` $\to$ `?`, `!!!!` $\to$ `!`); preserve hyphens and apostrophes inside words (`don't`, `state-of-the-art`).
- **Rationale:** Preserves syntactic sentence boundaries for transformer attention mechanisms while preventing duplicate punctuation tokens from dominating sequence length limits.

### 3.7 Casing and Named Entities
- **Policy:** Preserved by default (`lowercase: false`).
- **Tradeoff Analysis:**
  - *Cased Models (Default):* Preserves Acronyms (e.g., FEMA, WHO, UN, USAR), Proper Nouns (e.g., Texas, Nepal, Irma), and Shouted Urgency (e.g., "HELP NOW"). Essential for downstream Named Entity Recognition (NER in Phase 8).
  - *Uncased Models (Optional):* For classical ML (TF-IDF bag-of-words in Phase 4) or `distilbert-base-uncased` (Phase 5), lowercasing can be toggled via `configs/preprocessing.yaml`.

---

## 4. Pipeline Execution Order

To prevent regex interference, the preprocessing pipeline strictly enforces the following transformation sequence:

```mermaid
graph TD
    A[Raw Social Media Text] --> B[Unicode NFKC Normalization]
    B --> C[HTML Entity Decoding]
    C --> D[URL Masking -> URL]
    D --> E[User Mention Masking -> USER]
    E --> F[Hashtag Segmentation & Processing]
    F --> G[Emoji Processing]
    G --> H[Repeated Character Compression]
    H --> I[Punctuation Standardization]
    I --> J[Whitespace & Linebreak Collapsing]
    J --> K[Optional Lowercasing]
    K --> L[Processed Text Output]
```

---

## 5. Information Preservation Guarantees

1. **No Data Loss on Disk:** The raw files in `data/raw/` are opened strictly in read-only mode (`r` / `pd.read_csv`). No write or delete operation touches `data/raw/`.
2. **Column Preservation:** All processed datasets contain `id`, `event`, `source`, `text_raw`, `text_processed`, `lang`, `lang_conf`, `class_label`, and `split`.
3. **Split Integrity:** The original `train`, `dev`, and `test` assignments are preserved identically without any shuffling, re-partitioning, or cross-split leakage.
4. **Deterministic Output:** Given the same configuration, the pipeline is 100% deterministic and idempotent.
