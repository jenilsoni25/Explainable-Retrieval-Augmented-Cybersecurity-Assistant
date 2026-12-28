"""Week 03: NSL-KDD exploratory-analysis calculations (no model fitting).

Run from the repository root through run_week03.py (created in next step).
Reads only Week 01 verified source partitions, and never edits them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from src.week02_preprocessing import validate_input

FAMILIES = ("Normal", "DoS", "Probe", "R2L", "U2R")
COVERAGE_COLUMNS = ("protocol_type", "service", "flag", "attack_name")
NUMERIC_COLUMNS = ("duration", "src_bytes", "dst_bytes", "total_bytes")
RARE_CLASS_THRESHOLD_PCT = 1.0  # Explicit reporting convention, not a model rule.


def load_splits(project_root: str | Path = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the original Week 01 train/test CSVs."""
    folder = Path(project_root) / "data" / "processed"
    frames = []
    for split in ("train", "test"):
        path = folder / f"{split}_verified.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Week 01 verified data: {path}")
        frame = pd.read_csv(path, low_memory=False)
        validate_input(frame, split)  # Includes expected counts and label checks.
        frames.append(frame)
    return frames[0], frames[1]


def add_total_bytes(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive per-connection traffic volume without changing the input frame."""
    result = frame.copy()
    for column in ("duration", "src_bytes", "dst_bytes"):
        if column not in result.columns:
            raise ValueError(f"Missing required numeric column: {column}")
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid or negative values in {column}")
        result[column] = values
    result["total_bytes"] = result["src_bytes"] + result["dst_bytes"]
    if not np.isfinite(result["total_bytes"].to_numpy()).all():
        raise ValueError("Non-finite total_bytes encountered")
    return result


def family_comparison(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Counts, within-partition shares, and rare-class flags by family."""
    rows = []
    for family in FAMILIES:
        n_train = int(train["attack_family"].eq(family).sum())
        n_test = int(test["attack_family"].eq(family).sum())
        train_pct = 100.0 * n_train / len(train)
        test_pct = 100.0 * n_test / len(test)
        rows.append({
            "attack_family": family,
            "train_count": n_train,
            "train_pct": train_pct,
            "test_count": n_test,
            "test_pct": test_pct,
            "test_minus_train_pp": test_pct - train_pct,
            "rare_in_train_below_1pct": train_pct < RARE_CLASS_THRESHOLD_PCT,
            "rare_in_test_below_1pct": test_pct < RARE_CLASS_THRESHOLD_PCT,
        })
    if sum(row["train_count"] for row in rows) != len(train) or sum(row["test_count"] for row in rows) != len(test):
        raise ValueError("Unexpected attack family: count totals do not match")
    return pd.DataFrame(rows)


def numeric_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Full-population descriptive statistics; includes zero-heavy distributions."""
    rows = []
    for split, original in (("train", train), ("test", test)):
        frame = add_total_bytes(original)
        for col in NUMERIC_COLUMNS:
            values = frame[col].to_numpy(dtype=np.float64)
            rows.append({
                "split": split,
                "feature": col,
                "count": len(values),
                "zero_pct": 100.0 * np.mean(values == 0),
                "mean": float(np.mean(values)),
                "std_population": float(np.std(values)),
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.90)),
                "p95": float(np.quantile(values, 0.95)),
                "p99": float(np.quantile(values, 0.99)),
                "max": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def numeric_shift(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Two-sample KS effect size and descriptive shifts on raw traffic units.

    Large datasets can make even small KS differences statistically significant.
    Interpret D and quantiles, not p-value alone.
    """
    a = add_total_bytes(train)
    b = add_total_bytes(test)
    rows = []
    for col in NUMERIC_COLUMNS:
        x = a[col].to_numpy(dtype=np.float64)
        y = b[col].to_numpy(dtype=np.float64)
        result = ks_2samp(x, y, method="asymp")
        rows.append({
            "feature": col,
            "ks_statistic_D": float(result.statistic),
            "ks_pvalue": float(result.pvalue),
            "train_median": float(np.median(x)),
            "test_median": float(np.median(y)),
            "train_p99": float(np.quantile(x, 0.99)),
            "test_p99": float(np.quantile(y, 0.99)),
            "zero_pct_difference_test_minus_train": 100.0 * (np.mean(y == 0) - np.mean(x == 0)),
        })
    return pd.DataFrame(rows)


def category_comparison(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return coverage summary and per-category share comparison.

    `attack_name` is included for label coverage only, never as a model input.
    Jensen-Shannon divergence (base 2) ranges from 0 to 1 bit.
    """
    coverage = []
    details = []
    for column in COVERAGE_COLUMNS:
        if column not in train.columns or column not in test.columns:
            raise ValueError(f"Missing category column: {column}")
        t = train[column].astype(str)
        s = test[column].astype(str)
        tr_counts = t.value_counts()
        te_counts = s.value_counts()
        tr_set, te_set = set(tr_counts.index), set(te_counts.index)
        union = sorted(tr_set | te_set)
        tr_share = tr_counts.reindex(union, fill_value=0).to_numpy(dtype=float) / len(t)
        te_share = te_counts.reindex(union, fill_value=0).to_numpy(dtype=float) / len(s)
        unseen = te_set - tr_set
        role = "target_label_only" if column == "attack_name" else "input_feature"
        coverage.append({
            "column": column,
            "role": role,
            "train_unique": len(tr_set),
            "test_unique": len(te_set),
            "shared_unique": len(tr_set & te_set),
            "train_only_categories": len(tr_set - te_set),
            "test_only_categories": len(unseen),
            "test_only_names": "|".join(sorted(unseen)),
            "test_rows_with_unseen_category": int(s.isin(unseen).sum()),
            "test_unseen_rows_pct": 100.0 * s.isin(unseen).mean(),
            "js_divergence_bits": float(jensenshannon(tr_share, te_share, base=2.0) ** 2),
        })
        for name in union:
            tr_num = int(tr_counts.get(name, 0))
            te_num = int(te_counts.get(name, 0))
            tr_pct = 100.0 * tr_num / len(t)
            te_pct = 100.0 * te_num / len(s)
            details.append({
                "column": column,
                "role": role,
                "category": name,
                "train_count": tr_num,
                "test_count": te_num,
                "train_pct": tr_pct,
                "test_pct": te_pct,
                "delta_pct_points_test_minus_train": te_pct - tr_pct,
                "abs_delta_pct_points": abs(te_pct - tr_pct),
                "coverage": "shared" if tr_num and te_num else ("train_only" if tr_num else "test_only"),
            })
    return pd.DataFrame(coverage), pd.DataFrame(details)
