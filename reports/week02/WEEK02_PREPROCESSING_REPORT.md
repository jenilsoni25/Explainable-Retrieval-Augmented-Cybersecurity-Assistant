# Week 02 — NSL-KDD Preprocessing and Leakage Audit

## Result
- Train: **125,973 rows × 122 encoded features**
- Test: **22,544 rows × 122 encoded features**
- Source network attributes: **41** (3 categorical, 33 variance-scaled, 5 binary passthrough)
- Original official train/test split and row order preserved; **no random split**.

## Encoding
- One-hot encode `protocol_type`, `service`, `flag` using **training-only category vocabularies**.
- Unseen test categories use `handle_unknown="ignore"`; their entire one-hot group becomes zeros.
- Training and test transformed matrices share the **same feature names and number of columns**.
- Unseen category counts are recorded in `unseen_categories.csv`.

## Scaling
- StandardScaler(with_mean=False) fitted **only on training** for 33 nonbinary numeric inputs.
- Test data is transformed with saved training statistics; **not independently fitted**.
- Mean centering is disabled to retain sparse representation; binary indicators are unchanged.
- The training means, variances and scaling standard deviations are in `train_scaling_statistics.csv`.

## Leakage controls
- `attack_name` (original label), `attack_family` (derived target), `binary_label` (derived target), and `difficulty_level` (benchmark metadata) are **excluded from X**.
- Labels saved separately under `data/week02/y_train.csv` and `y_test.csv`.
- `leakage_audit.csv` records all 45 input fields and their allowed/excluded role.
- **Limitation:** This audit excludes explicit target fields and metadata, but cannot prove other traffic attributes are free of spurious correlations, historical aggregation artifacts, or deployment-time availability issues.

## Reproducible outputs
- `data/week02/X_train.npz`, `X_test.npz` (SciPy CSR matrices)
- `data/week02/y_train.csv`, `y_test.csv`, `feature_names.csv`
- `artifacts/week02/preprocessor.joblib` (load only from trusted sources)
- `reports/week02/leakage_audit.csv`, `unseen_categories.csv`, `train_scaling_statistics.csv`, `preprocessing_metadata.json`

## Verification
- Exact schema, clean numeric data and consistent binary/family labels validated before processing.
- Training-only fit, aligned test features, non-finite checks, and explicit leakage exclusion enforced.
- Run `python -m unittest discover -s tests -p "test_week02.py" -v` to test unseen categories, train-only scaling, leakage prevention and schema validation.

## Interpretive note
- Encoded dataset **does not** contain model predictions or performance results. Those belong to a later modeling task.
