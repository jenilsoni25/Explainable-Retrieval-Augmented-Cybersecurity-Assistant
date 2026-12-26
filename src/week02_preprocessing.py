"""Week 02 feature schema and train-only NSL-KDD preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.label_mapping import ATTACK_MAP

FEATURES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins',
    'logged_in', 'num_compromised', 'root_shell', 'su_attempted',
    'num_root', 'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count',
    'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
]
CATEGORICAL = ['protocol_type', 'service', 'flag']
BINARY = ['land', 'logged_in', 'root_shell', 'is_host_login', 'is_guest_login']
CONTINUOUS = [c for c in FEATURES if c not in CATEGORICAL + BINARY]
EXCLUDED = ['attack_name', 'difficulty_level', 'attack_family', 'binary_label']
EXPECTED_COLUMNS = FEATURES + EXCLUDED
EXPECTED_ROWS = {'train': 125973, 'test': 22544}
ALLOWED_FAMILIES = {'Normal', 'DoS', 'Probe', 'R2L', 'U2R'}


def validate_input(frame: pd.DataFrame, split: str, enforce_rows: bool = True) -> pd.DataFrame:
    """Fail closed on missing/extra columns, malformed labels, NaN or infinity."""
    if split not in EXPECTED_ROWS:
        raise ValueError(f'Invalid split: {split}')
    if frame.columns.has_duplicates:
        raise ValueError(f'{split}: duplicate column names')
    missing = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(EXPECTED_COLUMNS))
    if missing or extra:
        raise ValueError(f'{split}: schema mismatch; missing={missing}; extra={extra}')
    if enforce_rows and len(frame) != EXPECTED_ROWS[split]:
        raise ValueError(f'{split}: expected {EXPECTED_ROWS[split]} rows, got {len(frame)}')
    if frame.isna().any().any():
        raise ValueError(f'{split}: missing values detected')
    for col in CATEGORICAL + ['attack_name', 'attack_family', 'binary_label']:
        if (frame[col].astype('string').str.strip() == '').any():
            raise ValueError(f'{split}: blank values in {col}')
    bad_families = set(frame['attack_family'].unique()) - ALLOWED_FAMILIES
    if bad_families:
        raise ValueError(f'{split}: invalid families: {bad_families}')
    desired_binary = np.where(frame['attack_family'] == 'Normal', 'Benign', 'Attack')
    if not np.array_equal(frame['binary_label'].to_numpy(), desired_binary):
        raise ValueError(f'{split}: binary_label contradicts attack_family')
    if not (frame['attack_name'].astype(str).eq('normal') == frame['attack_family'].eq('Normal')).all():
        raise ValueError(f'{split}: normal attack name/family contradiction')

        # Verify attack names against the documented Week 01 taxonomy.
    expected_families = frame['attack_name'].astype(str).map(ATTACK_MAP)

    if expected_families.isna().any():
        unknown = sorted(
            frame.loc[expected_families.isna(), 'attack_name']
            .astype(str).unique().tolist()
        )
        raise ValueError(f'{split}: unknown attack names: {unknown}')

    if not expected_families.eq(frame['attack_family']).all():
        raise ValueError(
            f'{split}: attack_name and attack_family mapping mismatch'
        )




    for col in CONTINUOUS + BINARY:
        converted = pd.to_numeric(frame[col], errors='coerce').to_numpy(dtype=np.float64)
        if not np.isfinite(converted).all():
            raise ValueError(f'{split}: invalid numeric values in {col}')
    for col in BINARY:
        if not frame[col].isin([0, 1]).all():
            raise ValueError(f'{split}: non-binary values in {col}')
    return frame


def input_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select exactly the documented 41 features, never labels or difficulty."""
    out = frame.loc[:, FEATURES].copy()
    for col in CATEGORICAL:
        out[col] = out[col].astype(str)
    for col in CONTINUOUS + BINARY:
        out[col] = pd.to_numeric(out[col]).astype('float64')
    return out


def make_preprocessor() -> ColumnTransformer:
    """Sparse output: scale with TRAIN standard deviations but do not mean-center."""
    return ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32), CATEGORICAL),
            ('num', StandardScaler(with_mean=False), CONTINUOUS),
            ('binary', 'passthrough', BINARY),
        ],
        remainder='drop',
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def transform_to_csr(transformer: ColumnTransformer, frame: pd.DataFrame) -> sparse.csr_matrix:
    transformed = transformer.transform(input_features(frame))
    result = sparse.csr_matrix(transformed, dtype=np.float32)
    if result.data.size and not np.isfinite(result.data).all():
        raise ValueError('Output contains NaN or infinity')
    return result


def unseen_categories(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    return {
        col: {
            'train_unique_count': int(train[col].nunique()),
            'test_unique_count': int(test[col].nunique()),
            'unseen_test_categories': sorted(set(test[col].astype(str)) - set(train[col].astype(str))),
            'unseen_test_rows': int((~test[col].astype(str).isin(set(train[col].astype(str)))).sum()),
        }
        for col in CATEGORICAL
    }


def feature_audit() -> pd.DataFrame:
    rows = []
    for col in EXPECTED_COLUMNS:
        if col in EXCLUDED:
            role = 'EXCLUDED'
            if col == 'attack_name':
                reason = 'Original ground-truth attack label (target information)'
            elif col == 'attack_family':
                reason = 'Derived multiclass target'
            elif col == 'binary_label':
                reason = 'Derived binary target'
            else:
                reason = 'Benchmark difficulty metadata, not a deployable traffic measurement'
        else:
            role = 'INPUT'
            reason = ('One-hot encoded categorical traffic feature' if col in CATEGORICAL else
                      'Unscaled 0/1 traffic indicator' if col in BINARY else
                      'Training-statistics variance-scaled traffic feature')
        rows.append({'column': col, 'role': role, 'reason': reason})
    return pd.DataFrame(rows)
