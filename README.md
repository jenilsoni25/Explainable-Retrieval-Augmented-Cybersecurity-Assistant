# Explainable Retrieval-Augmented Cybersecurity Assistant for Network Threat Detection

**Brainy Beam Internship Project | Data Science & Machine Learning**

[![Project status](https://img.shields.io/badge/Project-Week%2001%20%26%2002%20Completed-2ea44f)](https://github.com/jenilsoni25/Explainable-Retrieval-Augmented-Cybersecurity-Assistant)
[![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-blue)](https://www.unb.ca/cic/datasets/nsl.html)
[![Python](https://img.shields.io/badge/Language-Python-3776AB)](https://www.python.org/)

## Overview

This repository contains the **completed Week 01 and Week 02 data preparation tasks** for the *Explainable Retrieval-Augmented Cybersecurity Assistant for Network Threat Detection* project.

The implementation acquires and validates the **NSL-KDD** intrusion-detection benchmark, documents its attack labels, retains the supplied train/test partitions, and creates consistently encoded, scaled, leakage-audited feature matrices. It includes reproducible Python scripts, source and quality documentation, verification tests, and generated reports.

**Scope of this README:** Implemented work through **Week 02 only**. No model accuracy, intrusion-detection predictions, explanations, or RAG outputs are claimed.

## Completed task summary

| Week | Assigned task | Completion |
|---|---|---|
| **01** | Acquire NSL-KDD; document attack labels and the split protocol; validate partitions, schema, and feature availability | **Completed** |
| **02** | Encode protocol/service/flag; handle unknown categories; scale numerical values using training statistics; audit leakage-prone fields | **Completed** |

### Verified dataset and preprocessing results

| Metric | Training | Testing |
|---|---:|---:|
| Source file | `KDDTrain+.txt` | `KDDTest+.txt` |
| Records | **125,973** | **22,544** |
| Original source columns | 43 | 43 |
| Week 01 verified columns | 45 | 45 |
| Original network attributes | 41 | 41 |
| Week 02 encoded model-input columns | **122** | **122** |
| Supplied split and row order | Preserved | Preserved |

The Week 02 pipeline completed successfully on both Week 01 outputs, and **all six automated unit tests passed**.

---

## Dataset: NSL-KDD

NSL-KDD is a benchmark of network connection records with normal and attack traffic. Each source record contains:

- **41 network traffic features** (categorical and numeric).
- **`attack_name`** — the original connection/attack label.
- **`difficulty_level`** — benchmark metadata.

Week 01 retains those 43 columns and adds two derived targets:

- **`attack_family`** — one of `Normal`, `DoS`, `Probe`, `R2L`, or `U2R`.
- **`binary_label`** — `Benign` for normal activity and `Attack` otherwise.

### Data sources and provenance

| Partition | Hosting location | Input delimiter | Expected MD5 |
|---|---|---|---|
| `KDDTrain+.txt` | [Zenodo-hosted mirror](https://zenodo.org/records/17424143) | Tab | `120b13c9092ab72d4902f2079143cc2c` |
| `KDDTest+.txt` | [jmnwong GitHub mirror](https://github.com/jmnwong/NSL-KDD-Dataset) | Comma | `7c6d1b1af246690766394920d6b4c751` |

Background information: [University of New Brunswick — NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html).

**Provenance note:** The two files were obtained from *different mirrors*. The recorded MD5 values are project-pinned consistency checks; the test-file MD5 was calculated locally and is not represented as a source-published checksum. Checksum agreement alone is not proof of source authenticity.

### Documented attack-family mapping

The dataset provides attack **names**, not the project-defined family labels. The mapping is maintained in [`docs/attack_mapping.csv`](docs/attack_mapping.csv) and validated by [`src/label_mapping.py`](src/label_mapping.py).

| Family | Description | Training records | Testing records |
|---|---|---:|---:|
| Normal | Legitimate network activity | 67,343 | 9,711 |
| DoS | Denial of Service | 45,927 | 7,460 |
| Probe | Network probing and scanning | 11,656 | 2,421 |
| R2L | Remote-to-Local | 995 | 2,885 |
| U2R | User-to-Root | 52 | 67 |
| **Total** | | **125,973** | **22,544** |

The selected mapping has **40 unique names**, including `httptunnel` → `R2L` and `worm` → `DoS`. Published NSL-KDD studies sometimes use different attack-family conventions; comparisons must account for the mapping used.

Week 01 identified **17 attack names appearing in testing but not in training**. These are unseen *attack names* and should not be confused with unseen categorical feature values.

---

## Week 01 — Dataset acquisition and verification

**Task:** Acquire NSL-KDD, document attack labels and split protocol, inspect feature availability, and validate the original partitions.

### Implemented checks

1. Obtain the documented source records and compare file checksums with pinned values.
2. Parse the training file as tab-separated and the testing file as comma-separated.
3. Verify the expected **43 source columns** and official row counts.
4. Normalize original attack names and map them into the five documented families.
5. Derive the binary `Benign`/`Attack` label and preserve source labels/metadata.
6. Check missing cells, duplicate full rows, invalid or infinite numeric data, binary indicators, and out-of-range rate fields.
7. Verify attack-family distributions and record all available network features.
8. **Preserve the original KDDTrain+ and KDDTest+ partitions** without random recombination or re-splitting.

The generated quality report records **zero issues for its reported missingness, duplicate, numeric, binary, and rate checks** on both partitions.

### Week 01 deliverables

| File | Contents |
|---|---|
| `data/processed/train_verified.csv` | Verified training data (45 columns) |
| `data/processed/test_verified.csv` | Verified testing data (45 columns) |
| `docs/attack_mapping.csv` | Attack-name taxonomy and binary label mapping |
| `docs/feature_groups.md` | Network feature-group descriptions |
| `reports/WEEK01_DATASET_VALIDATION_REPORT.md` | Week 01 validation report |
| `reports/data_quality_summary.csv` | Data-quality check outcomes |
| `reports/dataset_metadata.json` | Dataset sources, checksums, row counts, and protocols |
| `reports/feature_inventory.csv` | Inventory of the 41 network attributes |
| `reports/train_family_distribution.csv` and `reports/test_family_distribution.csv` | Family frequencies |
| `reports/train_attack_name_distribution.csv` and `reports/test_attack_name_distribution.csv` | Original attack-name frequencies |
| `reports/unseen_test_attacks.csv` | Test attack names not seen in training |
| `reports/attack_family_mapping.csv` | Documented mapping used by the pipeline |

Detailed findings: [Week 01 validation report](reports/WEEK01_DATASET_VALIDATION_REPORT.md).

---

## Week 02 — Encoding, scaling, and leakage audit

**Task:** Encode categorical protocol/service/flag values with unknown-category handling; scale numerical inputs using **training-only statistics**; exclude direct target and benchmark metadata fields from model inputs.

### Feature transformation

The **41 original traffic attributes** are processed as follows:

| Group | Original inputs | Transformation | Output columns |
|---|---:|---|---:|
| `protocol_type` | 1 | One-hot encode 3 training categories | 3 |
| `service` | 1 | One-hot encode 70 training categories | 70 |
| `flag` | 1 | One-hot encode 11 training categories | 11 |
| Nonbinary numeric attributes | 33 | Scale with training-fitted `StandardScaler(with_mean=False)` | 33 |
| Binary indicators | 5 | Pass through unchanged | 5 |
| **Total** | **41** | | **122** |

The five binary passthrough fields are `land`, `logged_in`, `root_shell`, `is_host_login`, and `is_guest_login`.

**Encoding:** `OneHotEncoder(handle_unknown="ignore")` learns category vocabularies from the training partition only. An unseen test category produces zeros for its corresponding one-hot group rather than causing a dimension mismatch. The transformed train/test matrices have identical ordered feature columns.

**Actual category audit:** No unseen test category values occurred in these benchmark inputs:

| Categorical field | Unique training values | Unique testing values | Rows with unseen test values |
|---|---:|---:|---:|
| `protocol_type` | 3 | 3 | 0 |
| `service` | 70 | 64 | 0 |
| `flag` | 11 | 11 | 0 |

The unit tests separately exercise unknown-category handling.

**Scaling:** The 33 selected numerical features are fitted using **training data only**. The stored training scale parameters are then used to transform the test partition. `with_mean=False` avoids mean centering and supports sparse output; it does *not* imply that scaled columns have zero mean. The final matrices are saved as SciPy CSR `.npz` files.

### Leakage audit

These four columns are **excluded from the model input matrices**:

| Excluded field | Why it is excluded |
|---|---|
| `attack_name` | Original ground-truth attack label |
| `attack_family` | Derived multiclass target |
| `binary_label` | Derived binary target |
| `difficulty_level` | Benchmark difficulty metadata, not a deployable network measurement |

The target files `y_train.csv` and `y_test.csv` store **`attack_name`, `attack_family`, and `binary_label`** separately from input features. `difficulty_level` is excluded from the matrices and target files. The full decisions for **45 input columns** are recorded in [`reports/week02/leakage_audit.csv`](reports/week02/leakage_audit.csv).

**Audit boundary:** Explicit label/metadata removal prevents those direct leakage paths. It does not establish that all remaining traffic features are free of correlation artifacts or are available at real-world detection time.

### Week 02 outputs

| File | Contents |
|---|---|
| `data/week02/X_train.npz` | Training feature matrix: **125,973 × 122** |
| `data/week02/X_test.npz` | Testing feature matrix: **22,544 × 122** |
| `data/week02/y_train.csv` | Training target columns |
| `data/week02/y_test.csv` | Testing target columns |
| `data/week02/feature_names.csv` | Names of the 122 transformed features |
| `artifacts/week02/preprocessor.joblib` | Saved fitted `ColumnTransformer` |
| `reports/week02/leakage_audit.csv` | Included/excluded column audit |
| `reports/week02/unseen_categories.csv` | Train/test categorical vocabulary comparison |
| `reports/week02/train_scaling_statistics.csv` | Training means, variances, and scale factors |
| `reports/week02/preprocessing_metadata.json` | Shape, library, encoder, and scaling metadata |
| `reports/week02/WEEK02_PREPROCESSING_REPORT.md` | Week 02 implementation and verification summary |

Detailed findings: [Week 02 preprocessing report](reports/week02/WEEK02_PREPROCESSING_REPORT.md) and [Week 02 setup guide](docs/WEEK02_SETUP_GUIDE.md).

### Automated verification

The pipeline completed with:

```text
[PASS] WEEK 02 preprocessing
Train (125973, 122), Test (22544, 122); feature count 122
Excluded leakage/metadata fields: ['attack_name', 'difficulty_level', 'attack_family', 'binary_label']
Outputs: data/week02/, reports/week02/, artifacts/week02/
```

**All six unit tests passed**, verifying schema/label validity, rejection of missing or extra columns, contradictory label and attack-family mapping rejection, unknown-category handling and aligned columns, and no scaler refit on test data.

---

## Repository structure

```text
Explainable-Retrieval-Augmented-Cybersecurity-Assistant/
├── artifacts/
│   └── week02/
│       └── preprocessor.joblib
├── data/
│   ├── raw/
│   │   ├── KDDTrain+.txt
│   │   └── KDDTest+.txt
│   ├── processed/
│   │   ├── train_verified.csv
│   │   └── test_verified.csv
│   └── week02/
│       ├── X_train.npz
│       ├── X_test.npz
│       ├── y_train.csv
│       ├── y_test.csv
│       └── feature_names.csv
├── docs/
│   ├── attack_mapping.csv
│   ├── feature_groups.md
│   └── WEEK02_SETUP_GUIDE.md
├── reports/
│   ├── WEEK01_DATASET_VALIDATION_REPORT.md
│   ├── attack_family_mapping.csv
│   ├── data_quality_summary.csv
│   ├── dataset_metadata.json
│   ├── feature_inventory.csv
│   ├── train_family_distribution.csv
│   ├── test_family_distribution.csv
│   ├── train_attack_name_distribution.csv
│   ├── test_attack_name_distribution.csv
│   ├── unseen_test_attacks.csv
│   └── week02/
│       ├── WEEK02_PREPROCESSING_REPORT.md
│       ├── leakage_audit.csv
│       ├── unseen_categories.csv
│       ├── train_scaling_statistics.csv
│       └── preprocessing_metadata.json
├── src/
│   ├── label_mapping.py
│   └── week02_preprocessing.py
├── tests/
│   └── test_week02.py
├── run_week01_corrected.py
├── run_week02.py
├── requirements.txt
├── requirements-week02.txt
├── .gitignore
└── README.md
```

Some datasets and reports are generated by the corresponding scripts; the environment, cache files, diagnostics, and local backups are not part of the core project structure.

## Installation and execution

Run the commands below from the **repository root**.

### 1. Get the code

```bash
git clone https://github.com/jenilsoni25/Explainable-Retrieval-Augmented-Cybersecurity-Assistant.git
cd Explainable-Retrieval-Augmented-Cybersecurity-Assistant
```

If the repository already exists locally, open that folder instead of cloning again.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in **Windows Git Bash**:

```bash
source .venv/Scripts/activate
```

Or in **Windows PowerShell**:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-week02.txt
```

Required libraries include **pandas**, **requests**, **NumPy**, **SciPy**, **scikit-learn**, and **joblib**.

### 4. Run Week 01

```bash
python run_week01_corrected.py
```

This verifies the input benchmark files (downloading them when needed), validates the data, and writes the verified CSVs and Week 01 reports.

### 5. Run Week 02

```bash
python run_week02.py
```

This reads `data/processed/train_verified.csv` and `data/processed/test_verified.csv`, generates the aligned sparse feature matrices, saves the fitted transformer, and writes Week 02 audit reports.

### 6. Run Week 02 unit tests

```bash
python -m unittest discover -s tests -p "test_week02.py" -v
```

A successful run ends with `Ran 6 tests` and `OK`.

### 7. Inspect generated feature matrices

```python
from scipy.sparse import load_npz

X_train = load_npz("data/week02/X_train.npz")
X_test = load_npz("data/week02/X_test.npz")
print("Train:", X_train.shape)
print("Test:", X_test.shape)
```

Expected dimensions:

```text
Train: (125973, 122)
Test: (22544, 122)
```

**Security note:** Load the saved `preprocessor.joblib` only if you trust the source of the file; loading untrusted serialized Python objects is unsafe.

## Implementation notes and limitations

- Official training and testing partitions are retained; no random recombination is used.
- The encoder and scaler are fitted on **training inputs only**.
- Attack labels and benchmark difficulty metadata are not present in either feature matrix.
- NSL-KDD is a benchmark with substantial class imbalance and does not fully represent current production traffic.
- Training/test feature alignment and six automated tests have been verified. This repository does **not** report model-training or prediction-performance results.

## Author

**Jenil Soni**
M.Sc. Data Science
Brainy Beam Internship Project
GitHub: [jenilsoni25](https://github.com/jenilsoni25)
