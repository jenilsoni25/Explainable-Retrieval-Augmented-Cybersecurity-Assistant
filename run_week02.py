"""Run from repo root: python run_week02.py"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn

from src.week02_preprocessing import (
    BINARY, CATEGORICAL, CONTINUOUS, EXCLUDED, EXPECTED_ROWS, FEATURES,
    feature_audit, input_features, make_preprocessor, transform_to_csr,
    unseen_categories, validate_input,
)

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'data' / 'processed'
OUTPUT_DIR = ROOT / 'data' / 'week02'
REPORTS = ROOT / 'reports' / 'week02'
MODELS = ROOT / 'artifacts' / 'week02'


def main() -> None:
    paths = {s: INPUT_DIR / f'{s}_verified.csv' for s in ('train', 'test')}
    for split, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing Week 01 output: {path}. Run python run_week01_corrected.py first.')

    train, test = (pd.read_csv(paths[s], low_memory=False) for s in ('train', 'test'))
    validate_input(train, 'train')
    validate_input(test, 'test')
    assert len(FEATURES) == 41 and len(CATEGORICAL) == 3 and len(CONTINUOUS) == 33 and len(BINARY) == 5

    transformer = make_preprocessor()
    # Only training input data is used for fit: no test statistics or test categories.
    X_train = sparse.csr_matrix(transformer.fit_transform(input_features(train)), dtype=np.float32)
    X_test = transform_to_csr(transformer, test)
    names = list(transformer.get_feature_names_out())
    if X_train.shape != (EXPECTED_ROWS['train'], len(names)) or X_test.shape != (EXPECTED_ROWS['test'], len(names)):
        raise AssertionError('Row count or aligned feature dimension mismatch')
    if len(set(names)) != len(names):
        raise AssertionError('Encoded feature names are not unique')
    if any(any(bad.lower() in name.lower() for bad in EXCLUDED) for name in names):
        raise AssertionError('Leakage-prone input column in encoded feature names')
    if any(not np.isfinite(x.data).all() for x in (X_train, X_test)):
        raise AssertionError('Non-finite encoded feature values')
    if X_train.shape[1] != X_test.shape[1]:
        raise AssertionError('Train/test feature dimensions are different')

    for directory in (OUTPUT_DIR, REPORTS, MODELS):
        directory.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(OUTPUT_DIR / 'X_train.npz', X_train)
    sparse.save_npz(OUTPUT_DIR / 'X_test.npz', X_test)
    # Labels are deliberately separate from the feature matrices.
    for split, frame in (('train', train), ('test', test)):
        frame.loc[:, ['attack_name', 'attack_family', 'binary_label']].to_csv(
            OUTPUT_DIR / f'y_{split}.csv', index=False
        )
    pd.DataFrame({'encoded_feature_name': names}).to_csv(OUTPUT_DIR / 'feature_names.csv', index=False)
    joblib.dump(transformer, MODELS / 'preprocessor.joblib')

    audit = feature_audit()
    audit.to_csv(REPORTS / 'leakage_audit.csv', index=False)
    unknowns = unseen_categories(train, test)
    pd.DataFrame([
        {'column': name, **data, 'unseen_test_categories': '|'.join(data['unseen_test_categories'])}
        for name, data in unknowns.items()
    ]).to_csv(REPORTS / 'unseen_categories.csv', index=False)

    scaler = transformer.named_transformers_['num']
    pd.DataFrame({
        'feature': CONTINUOUS,
        'train_mean_observed': scaler.mean_,
        'train_standard_deviation_used': scaler.scale_,
        'train_variance_observed': scaler.var_,
    }).to_csv(REPORTS / 'train_scaling_statistics.csv', index=False)

    metadata = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': 'NSL-KDD',
        'training_rows': int(X_train.shape[0]),
        'test_rows': int(X_test.shape[0]),
        'original_input_features': len(FEATURES),
        'categorical_columns': CATEGORICAL,
        'continuous_scaled_columns': CONTINUOUS,
        'binary_passthrough_columns': BINARY,
        'excluded_columns': EXCLUDED,
        'encoded_feature_count': len(names),
        'X_train_shape': list(X_train.shape),
        'X_test_shape': list(X_test.shape),
        'X_train_nonzero': int(X_train.nnz),
        'X_test_nonzero': int(X_test.nnz),
        'preprocessing_fit_split': 'train only',
        'scaler': 'StandardScaler(with_mean=False): training std scaling, without mean centering',
        'encoder': "OneHotEncoder(handle_unknown='ignore')",
        'unseen_test_categories': unknowns,
        'unknown_category_behavior': 'All zero columns for the corresponding one-hot group',
        'split_protocol': 'Original KDDTrain+ and KDDTest+ splits preserved',
        'row_order': 'Unchanged; X and y correspond positionally',
        'sklearn_version': sklearn.__version__,
        'numpy_version': np.__version__,
        'audit_scope': 'Explicit schema/label/difficulty audit; no claim that all predictive proxies are absent',
    }
    (REPORTS / 'preprocessing_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    report = f'''# Week 02 — NSL-KDD Preprocessing and Leakage Audit

## Result
- Train: **{X_train.shape[0]:,} rows × {X_train.shape[1]:,} encoded features**
- Test: **{X_test.shape[0]:,} rows × {X_test.shape[1]:,} encoded features**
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
'''
    (REPORTS / 'WEEK02_PREPROCESSING_REPORT.md').write_text(report, encoding='utf-8')
    print('[PASS] WEEK 02 preprocessing')
    print(f'Train {X_train.shape}, Test {X_test.shape}; feature count {len(names)}')
    print(f'Excluded leakage/metadata fields: {EXCLUDED}')
    print('Outputs: data/week02/, reports/week02/, artifacts/week02/')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'[FAILED] {exc}', file=sys.stderr)
        raise SystemExit(1)
