"""Week 03 NSL-KDD EDA tests using synthetic data only.

Run from the repository root:
    python -m unittest discover -s tests -p "test_week03.py" -v

These unit tests do not train models, fetch data, or modify Week 01/02 files.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from run_week03 import generate
from src.week03_analysis import (
    COVERAGE_COLUMNS,
    FAMILIES,
    NUMERIC_COLUMNS,
    add_total_bytes,
    category_comparison,
    family_comparison,
    numeric_shift,
    numeric_summary,
)


def make_frame(
    families: list[str],
    *,
    services: list[str] | None = None,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Build minimal test records with all Week 03 analysis columns."""
    n = len(families)
    if n == 0:
        raise ValueError("Synthetic test frames must be nonempty")
    if services is None:
        services = ["http" if i % 2 == 0 else "ftp" for i in range(n)]
    if names is None:
        names = ["normal" if family == "Normal" else "neptune" for family in families]
    if len(services) != n or len(names) != n:
        raise ValueError("Synthetic column lengths must match")
    return pd.DataFrame({
        "attack_family": families,
        "attack_name": names,
        "protocol_type": ["tcp" if i % 2 == 0 else "udp" for i in range(n)],
        "service": services,
        "flag": ["SF" if i % 2 == 0 else "REJ" for i in range(n)],
        "duration": [float(i * 2) for i in range(n)],
        "src_bytes": [float(i * 10) for i in range(n)],
        "dst_bytes": [float(i * 5) for i in range(n)],
    })


class TestWeek03Calculations(unittest.TestCase):
    def setUp(self) -> None:
        self.train = make_frame(["Normal", "DoS", "Probe", "R2L", "U2R", "Normal"])
        self.test = make_frame(
            ["Normal", "DoS", "Probe", "R2L", "U2R", "DoS"],
            services=["http", "smtp", "http", "smtp", "http", "smtp"],
            names=["normal", "neptune", "satan", "warezclient", "buffer_overflow", "apache2"],
        )

    def test_expected_analysis_columns(self) -> None:
        self.assertEqual(len(FAMILIES), 5)
        self.assertEqual(set(NUMERIC_COLUMNS), {"duration", "src_bytes", "dst_bytes", "total_bytes"})
        self.assertEqual(set(COVERAGE_COLUMNS), {"protocol_type", "service", "flag", "attack_name"})

    def test_family_totals_and_percentage_points(self) -> None:
        comparison = family_comparison(self.train, self.test)
        self.assertEqual(comparison["train_count"].sum(), len(self.train))
        self.assertEqual(comparison["test_count"].sum(), len(self.test))
        self.assertAlmostEqual(comparison["train_pct"].sum(), 100.0)
        self.assertAlmostEqual(comparison["test_pct"].sum(), 100.0)
        normal = comparison.set_index("attack_family").loc["Normal"]
        self.assertEqual(normal["train_count"], 2)
        self.assertEqual(normal["test_count"], 1)
        self.assertAlmostEqual(normal["test_minus_train_pp"], (1 / 6 - 2 / 6) * 100)

    def test_rare_family_threshold_is_strictly_below_one_percent(self) -> None:
        train = make_frame(["Normal"] * 199 + ["U2R"])
        test = make_frame(["Normal"] * 99 + ["U2R"])
        family = family_comparison(train, test).set_index("attack_family").loc["U2R"]
        self.assertAlmostEqual(family["train_pct"], 0.5)
        self.assertAlmostEqual(family["test_pct"], 1.0)
        self.assertTrue(bool(family["rare_in_train_below_1pct"]))
        self.assertFalse(bool(family["rare_in_test_below_1pct"]))

    def test_unrecognized_attack_family_is_rejected(self) -> None:
        invalid = self.train.copy()
        invalid.loc[0, "attack_family"] = "UNMAPPED"
        with self.assertRaisesRegex(ValueError, "Unexpected attack family"):
            family_comparison(invalid, self.test)

    def test_total_bytes_is_correct_and_does_not_mutate_source(self) -> None:
        before = self.train.copy(deep=True)
        result = add_total_bytes(self.train)
        pd.testing.assert_frame_equal(self.train, before)
        self.assertNotIn("total_bytes", self.train.columns)
        np.testing.assert_allclose(result["total_bytes"], result["src_bytes"] + result["dst_bytes"])
        self.assertEqual(result.loc[1, "total_bytes"], 15.0)

    def test_missing_numeric_feature_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required numeric column"):
            add_total_bytes(self.train.drop(columns="src_bytes"))

    def test_negative_nonfinite_and_nonnumeric_values_rejected(self) -> None:
        for bad_value in (-1, float("inf"), float("nan"), "invalid"):
            with self.subTest(bad_value=bad_value):
                altered = self.train.copy()
                altered["dst_bytes"] = altered["dst_bytes"].astype(object)
                altered.loc[0, "dst_bytes"] = bad_value
                with self.assertRaises(ValueError):
                    add_total_bytes(altered)

    def test_numeric_summary_counts_zeros_and_original_units(self) -> None:
        summary = numeric_summary(self.train, self.test)
        self.assertEqual(len(summary), 8)  # Four original/derived features x two splits.
        duration = summary.set_index(["split", "feature"]).loc[("train", "duration")]
        self.assertEqual(duration["count"], len(self.train))
        self.assertAlmostEqual(duration["zero_pct"], 100 / len(self.train))
        self.assertAlmostEqual(duration["median"], 5.0)
        self.assertAlmostEqual(duration["max"], 10.0)

    def test_numeric_shift_zero_for_identical_splits(self) -> None:
        shift = numeric_shift(self.train, self.train.copy())
        self.assertEqual(len(shift), 4)
        np.testing.assert_allclose(shift["ks_statistic_D"], 0.0, atol=1e-12)
        np.testing.assert_allclose(shift["zero_pct_difference_test_minus_train"], 0.0)

    def test_numeric_shift_detects_disjoint_distributions(self) -> None:
        shifted = self.train.copy()
        for feature in ("duration", "src_bytes", "dst_bytes"):
            shifted[feature] = shifted[feature] + 100000.0
        result = numeric_shift(self.train, shifted)
        np.testing.assert_allclose(result["ks_statistic_D"], 1.0)
        self.assertTrue((result["test_median"] > result["train_median"]).all())

    def test_category_coverage_detects_unseen_services_and_attacks(self) -> None:
        coverage, details = category_comparison(self.train, self.test)
        by_col = coverage.set_index("column")
        service = by_col.loc["service"]
        self.assertEqual(int(service["train_only_categories"]), 1)  # ftp
        self.assertEqual(int(service["test_only_categories"]), 1)   # smtp
        self.assertEqual(int(service["test_rows_with_unseen_category"]), 3)
        self.assertAlmostEqual(float(service["test_unseen_rows_pct"]), 50.0)
        self.assertEqual(service["test_only_names"], "smtp")
        self.assertGreater(float(service["js_divergence_bits"]), 0)
        attack = by_col.loc["attack_name"]
        self.assertEqual(attack["role"], "target_label_only")
        self.assertIn("apache2", attack["test_only_names"].split("|"))
        self.assertTrue((coverage.loc[coverage["column"] != "attack_name", "role"] == "input_feature").all())
        self.assertEqual(details.loc[(details["column"] == "service") & (details["category"] == "smtp"), "coverage"].iloc[0], "test_only")

    def test_js_divergence_zero_for_identical_categorical_distributions(self) -> None:
        coverage, _ = category_comparison(self.train, self.train.copy())
        np.testing.assert_allclose(coverage["js_divergence_bits"], 0.0, atol=1e-12)
        self.assertTrue((coverage["test_only_categories"] == 0).all())


class TestWeek03ReportGeneration(unittest.TestCase):
    def test_generate_seven_pngs_and_seven_reports(self) -> None:
        train = make_frame(["Normal", "DoS", "Probe", "R2L", "U2R", "Normal"])
        test = make_frame(
            ["Normal", "DoS", "Probe", "R2L", "U2R", "DoS"],
            services=["http", "smtp", "http", "smtp", "http", "smtp"],
        )
        original_train = train.copy(deep=True)
        original_test = test.copy(deep=True)
        with tempfile.TemporaryDirectory(prefix="week03_test_") as tmp:
            root = Path(tmp)
            reports = root / "reports"
            figures = root / "figures"
            generate(train, test, reports, figures)

            pngs = sorted(figures.glob("*.png"))
            self.assertEqual(len(pngs), 7)
            for png in pngs:
                with self.subTest(png=png.name):
                    self.assertGreater(png.stat().st_size, 1000)
                    self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            self.assertEqual(len(list(reports.glob("*.csv"))), 5)
            self.assertTrue((reports / "WEEK03_EDA_REPORT.md").is_file())
            metadata = json.loads((reports / "week03_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(metadata["model_fitted"])
            self.assertEqual(metadata["train_rows"], len(train))
            self.assertEqual(metadata["test_rows"], len(test))
            fam = pd.read_csv(reports / "attack_family_comparison.csv")
            self.assertEqual(int(fam["train_count"].sum()), len(train))
            self.assertEqual(int(fam["test_count"].sum()), len(test))

        pd.testing.assert_frame_equal(train, original_train)
        pd.testing.assert_frame_equal(test, original_test)


if __name__ == "__main__":
    unittest.main()
