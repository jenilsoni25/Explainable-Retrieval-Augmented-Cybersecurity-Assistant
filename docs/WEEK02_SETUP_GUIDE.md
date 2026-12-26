# Week 02 setup and submission guide

This folder adds the Week 02 preprocessing pipeline to the EXISTING Explainable-Retrieval-Augmented-Cybersecurity-Assistant repository. Do not replace Week 01 files.

## Install / Git Bash (Windows)

From your existing project root (the folder with `run_week01_corrected.py`):

```bash
source .venv/Scripts/activate
python --version
python -m pip install -r requirements.txt
python -m pip install -r requirements-week02.txt
```

Use Python 3.11–3.13 in your virtual environment if package installation on a newer version fails.

## Files to copy to the repository root

```text
run_week02.py
requirements-week02.txt
src/week02_preprocessing.py
tests/test_week02.py
docs/WEEK02_SETUP_GUIDE.md
```

Keep `src/label_mapping.py` from Week 01 unchanged. `src` is a Python namespace package and imports work when invoked from the repository root. Keep the source `train_verified.csv` and `test_verified.csv` as is.

## Run

```bash
# First, check that Week 01 outputs exist
ls -lh data/processed/train_verified.csv data/processed/test_verified.csv

# Run preprocessing (NO need to rerun Week 01 if existing outputs are correct)
python run_week02.py

# Independently verify edge cases
python -m unittest discover -s tests -p 'test_week02.py' -v
```

Expected main result: 125973 training and 22544 test rows. The exact number of encoded columns is inferred from unique training categories and printed when run; do not hardcode it. The test split can contain categorical values not seen during training; this is expected, not an error.

## Outputs created by the script

```text
data/week02/X_train.npz
             X_test.npz
             y_train.csv
             y_test.csv
             feature_names.csv
artifacts/week02/preprocessor.joblib
reports/week02/WEEK02_PREPROCESSING_REPORT.md
               preprocessing_metadata.json
               leakage_audit.csv
               unseen_categories.csv
               train_scaling_statistics.csv
```

The X matrices are sparse NPZ files, **not regular CSVs**. To load later:

```python
from scipy import sparse
import joblib
X_train = sparse.load_npz('data/week02/X_train.npz')
X_test = sparse.load_npz('data/week02/X_test.npz')
preprocessor = joblib.load('artifacts/week02/preprocessor.joblib')  # only trusted file
```

### Why this is leakage-safe for the requested explicit columns

- Input predictors are only the 41 network traffic features.
- `attack_name`, `attack_family`, `binary_label`, and `difficulty_level` are excluded from feature matrices.
- Both one-hot category vocabularies and scaler statistics are fitted exclusively on original KDDTrain+ records.
- The original KDDTest+ is only transformed. Unknown categories yield all-zero vectors for their category group.
- The labels are saved separately for Week 03 modeling.

This addresses explicit label/metadata leakage but does **not** prove all temporal, proxy or deployment leakage is absent. Feature availability at prediction time still requires review.

### Git add / commit / push

```bash
git status --short
git add run_week02.py requirements-week02.txt src/week02_preprocessing.py tests/test_week02.py docs/WEEK02_SETUP_GUIDE.md reports/week02/
# Add the generated matrices and model artifact only if they fit your repo's data/publication policy and Git size limits.
# Files already tracked by Git cannot be excluded just by adding them to .gitignore.
git diff --cached --check
git commit -m "Complete Week 02 NSL-KDD preprocessing and leakage audit"
git push origin main
```

Recommended: Commit source code, tests and reports. To keep the repository lean, put generated matrices and joblib in .gitignore **only if not already tracked**; include commands and documentation to regenerate them. For a separate deliverables archive, optionally package the generated outputs (without raw personal or sensitive information).

## README update

Add this paragraph to your existing README after Week 01:

> ## Week 02 – Encoding, Scaling and Leakage Audit
>
> Completed preprocessing of Week 01 NSL-KDD verified train/test partitions. Fit one-hot encoding (`protocol_type`, `service`, `flag`) with unseen-category handling and variance scaling of 33 nonbinary numerical features exclusively on the training partition. Preserved five binary indicators unchanged. Excluded `attack_name`, `difficulty_level`, `attack_family` and `binary_label` from the feature matrices. Saved aligned sparse matrices, labels, fitted transformer and audit reports. Run `python run_week02.py` and `python -m unittest discover -s tests -p "test_week02.py" -v`. See `reports/week02/WEEK02_PREPROCESSING_REPORT.md`.

## Submission

Share the specific repository tree/commit URL containing these files. Include `reports/week02/WEEK02_PREPROCESSING_REPORT.md` and tests. Do not claim the Week 02 run passed until you see `[PASS]` and the unit tests pass locally.
