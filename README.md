# Explainable Retrieval-Augmented Cybersecurity Assistant for Network Threat Detection

**Brainy Beam Internship Project | Data Science & Machine Learning**

[![Status](https://img.shields.io/badge/Weeks%2001%E2%80%9303-Completed-2ea44f)](https://github.com/jenilsoni25/Explainable-Retrieval-Augmented-Cybersecurity-Assistant)
[![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-blue)](https://www.unb.ca/cic/datasets/nsl.html)
[![Python](https://img.shields.io/badge/Language-Python-3776AB)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit%20tests-19%20passed-brightgreen)](#automated-tests)

## Project overview

This repository contains the **completed Week 01, Week 02, and Week 03 internship tasks** for a planned explainable cybersecurity assistant. The work so far prepares and investigates the **NSL-KDD** network intrusion detection benchmark.

- **Week 01 — Dataset verification:** Acquire the benchmark, document attack labels, validate data quality, and preserve the supplied train/test partitions.
- **Week 02 — Preprocessing:** Encode categorical traffic features, scale numeric features using training-only statistics, and exclude labels/metadata from model inputs.
- **Week 03 — Exploratory data analysis (EDA):** Visualize attack-family imbalance, connection duration, traffic volume, categorical coverage, and train/test distribution shifts.

**Current scope:** Data acquisition, preprocessing, EDA, visualization, and verification. **No intrusion-detection model has been trained or evaluated; no explainability or RAG system is claimed as implemented.**

### At a glance

| Metric | Training | Testing |
|---|---:|---:|
| NSL-KDD source | `KDDTrain+.txt` | `KDDTest+.txt` |
| Network connections | **125,973** | **22,544** |
| Original dataset columns | 43 | 43 |
| Week 01 verified columns | 45 | 45 |
| Original traffic features | 41 | 41 |
| Week 02 encoded model inputs | **122** | **122** |
| Original partition and record order | Preserved | Preserved |

**Verified outputs:** 7 Week 03 PNG charts, 5 Week 03 CSV tables, 1 EDA Markdown report, 1 metadata JSON, and **19 passing automated tests** (6 from Week 02 and 13 from Week 03).

## Quick start

Run commands from the **repository root**. If you already have the project folder, you do not need to clone it again.

**1. Clone the repository (first-time setup only)**

```bash
git clone https://github.com/jenilsoni25/Explainable-Retrieval-Augmented-Cybersecurity-Assistant.git
cd Explainable-Retrieval-Augmented-Cybersecurity-Assistant
```

**2. Create and activate a Python virtual environment**

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash
```

For Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

**3. Install dependencies**

```bash
python -m pip install -r requirements-week03.txt
```

This file also installs the Week 01 and Week 02 dependencies via their requirements files. Core packages include Pandas, NumPy, SciPy, scikit-learn, Matplotlib, Requests, and joblib.

**4. Run the completed tasks in order**

```bash
python run_week01_corrected.py
python run_week02.py
python run_week03.py
```

- Week 01 creates the verified CSVs and dataset-validation reports.
- Week 02 creates the encoded, aligned feature matrices and preprocessing reports.
- Week 03 creates the charts in `figures/week03/` and analysis outputs in `reports/week03/`.

**5. Run all automated tests**

```bash
python -m unittest discover -s tests -v
```

The last verified run reported **`Ran 19 tests`** and **`OK`**.

> **Important:** Week 03 works with the **original, unscaled Week 01 verified traffic values**, not the scaled Week 02 matrices. All analysis is descriptive; it does not fit a model or refit preprocessing.

---

## Dataset and labels

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) contains network-connection records labeled as normal or attack traffic. Each source row has **41 network features**, the original `attack_name`, and `difficulty_level` metadata (**43 columns**). Week 01 adds `attack_family` and `binary_label` for a total of **45 verified columns**.

| Field | Meaning |
|---|---|
| `attack_name` | Original normal/attack name supplied by NSL-KDD |
| `attack_family` | Derived label: Normal, DoS, Probe, R2L, or U2R |
| `binary_label` | Derived `Benign` or `Attack` label |
| `difficulty_level` | NSL-KDD benchmark metadata, not a model-input traffic measurement |

The attack-name taxonomy is recorded in [`docs/attack_mapping.csv`](docs/attack_mapping.csv) and implemented in [`src/label_mapping.py`](src/label_mapping.py). It covers **40 distinct names**, including `httptunnel` → `R2L` and `worm` → `DoS`. Published studies may use different mappings, so comparisons must take the taxonomy into account.

### Data provenance

| Input | Source mirror | Delimiter | Project-pinned MD5 |
|---|---|---|---|
| `KDDTrain+.txt` | [Zenodo mirror](https://zenodo.org/records/17424143) | Tab | `120b13c9092ab72d4902f2079143cc2c` |
| `KDDTest+.txt` | [jmnwong/NSL-KDD-Dataset](https://github.com/jmnwong/NSL-KDD-Dataset) | Comma | `7c6d1b1af246690766394920d6b4c751` |

The partitions came from **different mirrors**. These MD5 values are consistency checks used by this project; the test MD5 was calculated locally, not represented as a source-published checksum. Matching a checksum alone does not prove data authenticity.

---

## Week 01 — Dataset acquisition and validation

**Goal:** Verify NSL-KDD before using it in later analysis.

### Work completed

1. Acquire the documented training and testing files and check their hashes.
2. Parse the train file as tab-delimited and the test file as comma-delimited.
3. Verify **125,973 train rows**, **22,544 test rows**, and **43 original columns**.
4. Normalize attack names and map them into five families and binary labels.
5. Check missing values, duplicate rows, invalid/infinite numeric values, binary fields, and rate ranges.
6. Inventory all 41 features and retain the provided partitions without random re-splitting.
7. Identify attack names appearing only in the test partition.

The generated data-quality summary reports **zero issues** across its recorded missingness, duplicate, invalid-numeric, binary, and rate checks.

### Key outputs

| File | Description |
|---|---|
| `data/processed/train_verified.csv` | Verified train data (125,973 × 45) |
| `data/processed/test_verified.csv` | Verified test data (22,544 × 45) |
| `docs/attack_mapping.csv` | Attack-name to family/binary-label mapping |
| `docs/feature_groups.md` | Descriptions of network feature groups |
| `reports/data_quality_summary.csv` | Validation results |
| `reports/feature_inventory.csv` | Inventory of original features |
| `reports/dataset_metadata.json` | Sources, checksums, row counts, and parsing details |
| `reports/train_family_distribution.csv`, `reports/test_family_distribution.csv` | Split-specific class counts |
| `reports/unseen_test_attacks.csv` | Test-only attack names |

See the [full Week 01 validation report](reports/WEEK01_DATASET_VALIDATION_REPORT.md) for detailed evidence.

---

## Week 02 — Preprocessing and leakage audit

**Goal:** Prepare aligned machine-learning input features without learning preprocessing statistics from the test set.

### Feature processing

| Feature group | Original attributes | Processing | Final columns |
|---|---:|---|---:|
| `protocol_type` | 1 | One-hot encoding (3 train categories) | 3 |
| `service` | 1 | One-hot encoding (70 train categories) | 70 |
| `flag` | 1 | One-hot encoding (11 train categories) | 11 |
| Nonbinary numeric features | 33 | `StandardScaler(with_mean=False)` fitted on train only | 33 |
| Binary indicators | 5 | Unchanged passthrough | 5 |
| **Total** | **41** | | **122** |

The binary indicators are `land`, `logged_in`, `root_shell`, `is_host_login`, and `is_guest_login`.

- **Categorical encoding:** `OneHotEncoder(handle_unknown="ignore")` learns its vocabulary from **training only** and safely handles unseen categories. Neither supplied test partition contains an unseen predictor category.
- **Numeric scaling:** The scaler uses **training statistics only** and applies the fitted transformation to testing data. `with_mean=False` preserves sparse-friendly output; it does not mean the scaled columns have zero mean.
- **Feature alignment:** Train and test have the same **122 columns in the same order**, saved as sparse CSR matrices.

### Leakage-prone fields excluded from model inputs

| Field | Reason |
|---|---|
| `attack_name` | Original ground-truth label |
| `attack_family` | Derived multiclass target |
| `binary_label` | Derived binary target |
| `difficulty_level` | Benchmark metadata, not a deployable network traffic measurement |

Labels are stored separately in `y_train.csv` and `y_test.csv`. This removes these direct leakage paths but does **not** prove that every remaining feature is deployment-safe.

### Key outputs

| File | Description |
|---|---|
| `data/week02/X_train.npz` | Train inputs: **125,973 × 122** |
| `data/week02/X_test.npz` | Test inputs: **22,544 × 122** |
| `data/week02/y_train.csv`, `y_test.csv` | Ground-truth labels |
| `data/week02/feature_names.csv` | Ordered encoded feature names |
| `artifacts/week02/preprocessor.joblib` | Fitted preprocessing transformer |
| `reports/week02/leakage_audit.csv` | Included/excluded fields and reasoning |
| `reports/week02/unseen_categories.csv` | Test-vocabulary coverage audit |
| `reports/week02/train_scaling_statistics.csv` | Training-derived scaler statistics |
| `reports/week02/preprocessing_metadata.json` | Pipeline configuration and shapes |

**Verification:** All **6 Week 02 unit tests** passed, including schema checks, incorrect label/family detection, unknown-category handling, aligned columns, and no scaler refitting on test data.

See [Week 02 preprocessing report](reports/week02/WEEK02_PREPROCESSING_REPORT.md) and [setup guide](docs/WEEK02_SETUP_GUIDE.md).

---

## Week 03 — EDA, class imbalance and distribution shifts

**Goal:** Explore the supplied train/test partitions *before model fitting* through charts, summary statistics, and coverage/shift comparisons.

### 1. Attack-family imbalance

| Family | Train records | Train share | Test records | Test share | Test − train |
|---|---:|---:|---:|---:|---:|
| Normal | 67,343 | 53.458% | 9,711 | 43.076% | −10.383 pp |
| DoS | 45,927 | 36.458% | 7,460 | 33.091% | −3.367 pp |
| Probe | 11,656 | 9.253% | 2,421 | 10.739% | +1.486 pp |
| R2L | 995 | 0.790% | 2,885 | 12.797% | **+12.007 pp** |
| U2R | 52 | 0.041% | 67 | 0.297% | +0.256 pp |

**Findings:**

- With a descriptive *rare-class threshold of less than 1%*, **R2L is rare in training**; **U2R is rare in both partitions**.
- R2L rises from **0.79% of training** to **12.80% of testing**. This is a substantial class-proportion shift.
- Future evaluation should report performance by attack family; overall accuracy alone could conceal failures on small classes. **No model is evaluated here.**

![Train and test attack-family counts](figures/week03/01_attack_family_counts.png)

![Attack-family percentages](figures/week03/02_attack_family_percentages.png)

### 2. Connection duration and traffic volume

The analysis compares the original, **unscaled** values of `duration` (seconds), `src_bytes`, `dst_bytes`, and derived `total_bytes = src_bytes + dst_bytes` (bytes per connection).

| Feature | Train median | Test median | Train p99 | Test p99 | KS statistic (D) |
|---|---:|---:|---:|---:|---:|
| `duration` | 0 | 0 | 9,590.56 | 7,589.57 | 0.0769 |
| `src_bytes` | 44 | 54 | 54,540 | 283,618 | 0.0817 |
| `dst_bytes` | 0 | 46 | 25,519 | 26,032.04 | 0.1241 |
| `total_bytes` | 118 | 181 | 62,854 | 283,618 | 0.1288 |

The distributions are **zero-heavy and right-skewed**. Plots use `ln(1 + original value)` and a **shared pooled 99.5th-percentile display cutoff** to keep them readable; the plots annotate excluded percentages. **All records** remain in CSV statistics and Kolmogorov–Smirnov (KS) comparisons. KS D measures distribution difference, **not model performance**.

![Train and test connection duration distributions](figures/week03/03_connection_duration.png)

![Source, destination and total traffic volume distributions](figures/week03/04_traffic_volume_distributions.png)

### 3. Train/test categorical coverage

| Column | Role | Train unique | Test unique | Train-only | Test-only |
|---|---|---:|---:|---:|---:|
| `protocol_type` | Predictor | 3 | 3 | 0 | 0 |
| `service` | Predictor | 70 | 64 | **6** | 0 |
| `flag` | Predictor | 11 | 11 | 0 | 0 |
| `attack_name` | **Target label** | 23 | 38 | 2 | **17** |

- The three **predictor** fields have **no test-only categories**, although their value frequencies differ.
- There are **17 test-only attack names** in the **target label**, affecting **3,750 test rows (16.63%)**. These must not be described as unseen input feature categories.
- `service` has **six training-only values**, so the set of services differs across partitions.

![Categorical coverage across splits](figures/week03/05_category_coverage.png)

### 4. Categorical distribution shift

| Field | Jensen–Shannon divergence (bits) |
|---|---:|
| `protocol_type` | 0.0014 |
| `service` | 0.0676 |
| `flag` | 0.0568 |
| `attack_name` (**target**, not predictor) | 0.1622 |

Jensen–Shannon divergence summarizes differences in category **frequencies**; **0 indicates matching distributions**. The highest value listed is for the *target label*, which should not be interpreted as an input-feature shift.

Additional visualizations: [Categorical JS divergence](figures/week03/06_category_shift_js_divergence.png) · [Top service categories](figures/week03/07_top_service_categories.png).

### Week 03 deliverables

| Location | Contents |
|---|---|
| `figures/week03/` | Seven PNG figures |
| `reports/week03/attack_family_comparison.csv` | Family counts, shares and rare-class flags |
| `reports/week03/numeric_summary.csv` | Numeric distribution summaries |
| `reports/week03/numeric_shift.csv` | KS statistics and quantile comparisons |
| `reports/week03/category_coverage.csv` | Shared, train-only, and test-only categories |
| `reports/week03/category_distribution_comparison.csv` | Category-frequency comparisons |
| `reports/week03/week03_metadata.json` | EDA run metadata |
| `reports/week03/WEEK03_EDA_REPORT.md` | Full findings, caveats and interpretation |

**Reproduce:**

```bash
python run_week03.py
python -m unittest discover -s tests -p "test_week03.py" -v
```

**Verified:** `run_week03.py` completed successfully; all **13 Week 03 automated tests** passed. Read the [full EDA report](reports/week03/WEEK03_EDA_REPORT.md) for numerical evidence and limitations.

---

## Repository structure

```text
Explainable-Retrieval-Augmented-Cybersecurity-Assistant/
├── artifacts/
│   └── week02/preprocessor.joblib
├── data/
│   ├── raw/                   # Original benchmark files
│   ├── processed/             # Week 01 verified train/test CSVs
│   └── week02/                # Encoded matrices, targets and feature names
├── docs/
│   ├── attack_mapping.csv
│   ├── feature_groups.md
│   └── WEEK02_SETUP_GUIDE.md
├── figures/
│   └── week03/                # Seven generated PNG charts
├── reports/
│   ├── WEEK01_DATASET_VALIDATION_REPORT.md
│   ├── ...                    # Other Week 01 reports and CSVs
│   ├── week02/                # Preprocessing and leakage-audit reports
│   └── week03/                # Five CSVs, Markdown report, metadata JSON
├── src/
│   ├── label_mapping.py
│   ├── week02_preprocessing.py
│   └── week03_analysis.py
├── tests/
│   ├── test_week02.py
│   └── test_week03.py
├── run_week01_corrected.py
├── run_week02.py
├── run_week03.py
├── requirements.txt
├── requirements-week02.txt
├── requirements-week03.txt
└── README.md
```

Some directories contain generated outputs. Virtual environments, caches, temporary files, and local diagnostics are not shown.

## Automated tests

```bash
# Week 02 only (6 tests)
python -m unittest discover -s tests -p "test_week02.py" -v

# Week 03 only (13 tests)
python -m unittest discover -s tests -p "test_week03.py" -v

# All existing tests (19 tests)
python -m unittest discover -s tests -v
```

Last observed combined run:

```text
----------------------------------------------------------------------
Ran 19 tests in 2.082s

OK
```

The test suite verifies preprocessing schema and split alignment, target-family consistency, train-only fitting, EDA calculations, category/shift calculations, and generated plots/reports.

## Important limitations

- **NSL-KDD is a historical benchmark**, not a representative sample of modern live traffic. These data patterns should not be generalized to production networks without validation.
- **Train and test are kept separate.** The test partition is used for the assigned descriptive comparison, not for fitting feature transformations or selecting model parameters.
- **Rare classes and differing distributions matter.** Later evaluations should include class-wise metrics and uncertainty, especially for U2R and R2L.
- **Exploratory shift measurements are descriptive.** They do not prove that there is data leakage or establish how well a future model will perform.
- **Implementation ends at Week 03.** No model-training metrics, live threat detection, explainable predictions, interactive dashboard, or RAG assistant are reported as completed.
- **Security:** Only load `artifacts/week02/preprocessor.joblib` from a trusted source. Deserializing untrusted joblib files can execute code.

## Author

- **Jenil Soni**
- M.Sc. Data Science
- Brainy Beam Internship Project
- GitHub: [jenilsoni25](https://github.com/jenilsoni25)
