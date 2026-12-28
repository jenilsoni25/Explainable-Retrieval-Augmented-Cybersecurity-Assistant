"""Week 03 — NSL-KDD train/test exploratory analysis and visual reporting.

From the repository root:
    python run_week03.py

Reads Week 01 verified CSVs only. No model training and no changes to the
Week 01/02 datasets or fitted preprocessing artifacts.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Compatible with Git Bash, VS Code and headless CI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.week03_analysis import (
    COVERAGE_COLUMNS,
    FAMILIES,
    NUMERIC_COLUMNS,
    add_total_bytes,
    category_comparison,
    family_comparison,
    load_splits,
    numeric_shift,
    numeric_summary,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "week03"
FIGURES = ROOT / "figures" / "week03"
DPI = 150


def save_figure(fig: plt.Figure, name: str, figure_dir: Path) -> None:
    fig.tight_layout()
    fig.savefig(figure_dir / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_families(family: pd.DataFrame, figure_dir: Path) -> None:
    names = family["attack_family"].tolist()
    positions = np.arange(len(names))
    width = 0.37

    fig, ax = plt.subplots(figsize=(10, 5.5))
    train_bars = ax.bar(positions - width / 2, family["train_count"], width, label="Train")
    test_bars = ax.bar(positions + width / 2, family["test_count"], width, label="Test")
    ax.set_yscale("log")  # Makes rare classes visible beside majority classes.
    ax.set_xticks(positions, names)
    ax.set_ylabel("Number of records (log scale)")
    ax.set_title("NSL-KDD attack-family counts — train vs test")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    for bars in (train_bars, test_bars):
        ax.bar_label(bars, labels=[f"{int(b.get_height()):,}" for b in bars], padding=3, fontsize=8)
    ax.set_ylim(bottom=0.8, top=float(max(family["train_count"].max(), family["test_count"].max())) * 2.0)
    save_figure(fig, "01_attack_family_counts.png", figure_dir)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(positions - width / 2, family["train_pct"], width, label="Train")
    ax.bar(positions + width / 2, family["test_pct"], width, label="Test")
    ax.set_xticks(positions, names)
    ax.set_ylabel("Share of split (%)")
    ax.set_title("Attack-family class imbalance (percentages)")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    save_figure(fig, "02_attack_family_percentages.png", figure_dir)


def histogram_panel(ax: plt.Axes, x: np.ndarray, y: np.ndarray, feature: str) -> None:
    """Train/test density on log1p(raw units), with shared upper clipping *for plotting only*.

    The actual statistics and shift tests use the full unmodified data.
    """
    combined = np.concatenate((x, y))
    upper = float(np.quantile(combined, 0.995))
    if upper <= 0:
        upper = float(np.max(combined))
    if upper <= 0:
        upper = 1.0
    bins = np.linspace(0, np.log1p(upper), 56)
    if len(np.unique(bins)) < 2:
        bins = np.array([0, 1])
    for label, values in (("Train", x), ("Test", y)):
        selected = values[values <= upper]
        ax.hist(np.log1p(selected), bins=bins, histtype="step", linewidth=1.6,
                density=True, label=label)
    ax.set_title(feature)
    ax.set_xlabel("ln(1 + original value)")
    ax.set_ylabel("Density within displayed range")
    ax.grid(axis="y", alpha=0.15)
    ax.legend()
    ax.text(0.98, 0.96,
            f"Full-data pooled 99.5th pct cutoff: {upper:,.1f}\n"
            f">cutoff: train {100 * np.mean(x > upper):.2f}%, "
            f"test {100 * np.mean(y > upper):.2f}%",
            ha="right", va="top", transform=ax.transAxes,
            fontsize=8, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})


def plot_numeric_distributions(train: pd.DataFrame, test: pd.DataFrame, figure_dir: Path) -> None:
    a = add_total_bytes(train)
    b = add_total_bytes(test)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    histogram_panel(ax, a["duration"].to_numpy(float), b["duration"].to_numpy(float),
                    "Connection duration (seconds)")
    fig.suptitle("Connection duration — original, unscaled records", fontsize=12, y=1.02)
    save_figure(fig, "03_connection_duration.png", figure_dir)

    fig, axes = plt.subplots(3, 1, figsize=(11, 14))
    for ax, feature in zip(axes, ("src_bytes", "dst_bytes", "total_bytes")):
        histogram_panel(ax, a[feature].to_numpy(float), b[feature].to_numpy(float),
                        f"{feature} (bytes per connection)")
    fig.suptitle("Traffic-volume distributions — original, unscaled values", y=1.005, fontsize=13)
    save_figure(fig, "04_traffic_volume_distributions.png", figure_dir)


def plot_category_coverage(coverage: pd.DataFrame, figure_dir: Path) -> None:
    coverage = coverage.set_index("column").loc[list(COVERAGE_COLUMNS)]
    columns = ["shared_unique", "train_only_categories", "test_only_categories"]
    labels = ["Shared", "Train only", "Test only"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bottom = np.zeros(len(coverage))
    for col, label in zip(columns, labels):
        values = coverage[col].to_numpy(dtype=float)
        ax.bar(np.arange(len(coverage)), values, bottom=bottom, label=label)
        bottom += values
    ax.set_xticks(np.arange(len(coverage)), coverage.index.tolist())
    ax.set_ylabel("Number of distinct categories (union)")
    ax.set_title("Train/test categorical coverage (attack_name is target, not a predictor)")
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    save_figure(fig, "05_category_coverage.png", figure_dir)

    fig, ax = plt.subplots(figsize=(9, 5))
    vals = coverage["js_divergence_bits"].astype(float)
    bars = ax.bar(coverage.index.tolist(), vals.to_numpy())
    ax.bar_label(bars, labels=[f"{n:.4f}" for n in vals], padding=3, fontsize=9)
    ax.set_ylabel("Jensen–Shannon divergence (bits; 0 = identical)")
    ax.set_ylim(0, max(0.03, float(vals.max()) * 1.2))
    ax.set_title("Categorical distribution shift (attack_name = target label)")
    ax.grid(axis="y", alpha=0.15)
    save_figure(fig, "06_category_shift_js_divergence.png", figure_dir)


def plot_top_services(details: pd.DataFrame, figure_dir: Path) -> None:
    services = details.loc[details["column"] == "service"].copy()
    services["average_split_share"] = (services["train_pct"] + services["test_pct"]) / 2
    services = services.nlargest(12, "average_split_share").sort_values("average_split_share")
    y = np.arange(len(services))
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(y - 0.19, services["train_pct"], 0.38, label="Train")
    ax.barh(y + 0.19, services["test_pct"], 0.38, label="Test")
    ax.set_yticks(y, services["category"].tolist())
    ax.set_xlabel("Share of split (%)")
    ax.set_title("Most common service categories — train vs test")
    ax.legend()
    ax.grid(axis="x", alpha=0.15)
    save_figure(fig, "07_top_service_categories.png", figure_dir)


def report_text(fam: pd.DataFrame, coverage: pd.DataFrame, numeric: pd.DataFrame,
                shift: pd.DataFrame, train_rows: int, test_rows: int) -> str:
    family_lines = []
    for _, f in fam.iterrows():
        family_lines.append(
            f"| {f['attack_family']} | {int(f['train_count']):,} ({f['train_pct']:.3f}%) | "
            f"{int(f['test_count']):,} ({f['test_pct']:.3f}%) | "
            f"{f['test_minus_train_pp']:+.3f} pp |"
        )
    rare = fam.loc[fam["rare_in_train_below_1pct"] | fam["rare_in_test_below_1pct"]]
    rare_line = ", ".join(
        f"{r.attack_family} (train {r.train_pct:.3f}%; test {r.test_pct:.3f}%)"
        for r in rare.itertuples(index=False)
    ) or "None below the defined threshold"
    coverage_lines = [
        f"| `{r.column}` | {int(r.train_unique)} | {int(r.test_unique)} | "
        f"{int(r.train_only_categories)} | {int(r.test_only_categories)} | "
        f"{int(r.test_rows_with_unseen_category):,} | "
        f"{r.js_divergence_bits:.4f} |"
        for r in coverage.itertuples(index=False)
    ]
    shift_lines = [
        f"| `{r.feature}` | {r.ks_statistic_D:.4f} | {r.train_median:,.2f} | "
        f"{r.test_median:,.2f} | {r.train_p99:,.2f} | {r.test_p99:,.2f} |"
        for r in shift.itertuples(index=False)
    ]
    most_shifted_cat = coverage.sort_values("js_divergence_bits", ascending=False).iloc[0]
    r2l = fam.loc[fam["attack_family"] == "R2L"].iloc[0]
    unknown_attack = coverage.loc[coverage["column"] == "attack_name"].iloc[0]
    return f"""# Week 03 — NSL-KDD EDA, Imbalance and Train/Test Distribution Audit

## Scope and data
- **Train:** {train_rows:,} rows; **Test:** {test_rows:,} rows.
- Inputs: `data/processed/train_verified.csv` and `test_verified.csv` from Week 01.
- Raw/unscaled `duration`, `src_bytes`, `dst_bytes`, and derived `total_bytes` examined. No preprocessing refit or model training performed.
- Visuals are saved as PNG under `figures/week03/`; numerical evidence under `reports/week03/`.

## Attack-family counts and imbalance
| Family | Train count (share) | Test count (share) | Test − train |
|---|---:|---:|---:|
{chr(10).join(family_lines)}

**Rare-class convention:** A family with under 1% share in either partition is flagged as rare. {rare_line}.

**Notable shift:** R2L changes from {r2l['train_pct']:.3f}% in training to {r2l['test_pct']:.3f}% in testing ({r2l['test_minus_train_pp']:+.3f} percentage points).

## Categorical coverage and distribution differences
| Column | Train unique | Test unique | Train-only categories | Test-only categories | Affected test rows | JS divergence (bits) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(coverage_lines)}

- `attack_name` is **a target label**, not a model input. It has {int(unknown_attack['test_only_categories'])} test-only attack names across {int(unknown_attack['test_rows_with_unseen_category']):,} test rows ({unknown_attack['test_unseen_rows_pct']:.2f}%).
- The largest measured categorical JS divergence across the audited categories is in `{most_shifted_cat['column']}` ({most_shifted_cat['js_divergence_bits']:.4f} bits). The `attack_name` row is a target-label distribution, not a predictor distribution.
- **Category coverage and category frequencies are different:** No test-only predictor category does not imply identical frequency distributions.

## Numeric distribution comparison
| Feature | KS D | Train median | Test median | Train p99 | Test p99 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(shift_lines)}

- KS D measures differences in the empirical cumulative distributions; it is not model accuracy or a causal estimate. Sample size can make p-values small even for modest differences.
- The charts display `ln(1 + original value)` to show heavy-tailed and zero-heavy variables. They use a **common pooled 99.5th-percentile display cutoff**, with excluded percentages annotated. CSV statistics and KS tests use **all records**, without clipping.
- Mean, median, p90/p95/p99, maximum, standard deviation and percentage zeros appear in `numeric_summary.csv`.

## Figures
- `01_attack_family_counts.png` — family counts, log-scaled y-axis.
- `02_attack_family_percentages.png` — percentage imbalance by split.
- `03_connection_duration.png` — train/test duration distributions.
- `04_traffic_volume_distributions.png` — source, destination and total bytes.
- `05_category_coverage.png` — shared/train-only/test-only categories.
- `06_category_shift_js_divergence.png` — categorical divergence.
- `07_top_service_categories.png` — frequent service share comparison.

## Limitations and modeling-readiness observations
- NSL-KDD is a benchmark; class shares and shifts should not be assumed to describe contemporary production traffic.
- Some attack types appear only in test. Explicitly report them rather than treating them as unknown input-feature categories.
- Small families can make later class-specific estimates unstable. Consider per-family metrics and uncertainty during future evaluation (no model is trained in this task).
- The visual inspection is descriptive. Shift metrics do not establish that features are leaked or that a model will perform poorly.
- Do not combine the supplied test set into training data for fitting transformations or model selection.
"""


def generate(train: pd.DataFrame, test: pd.DataFrame, reports_dir: Path, figures_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fam = family_comparison(train, test)
    nums = numeric_summary(train, test)
    shifts = numeric_shift(train, test)
    coverage, details = category_comparison(train, test)

    for filename, table in (
        ("attack_family_comparison.csv", fam),
        ("numeric_summary.csv", nums),
        ("numeric_shift.csv", shifts),
        ("category_coverage.csv", coverage),
        ("category_distribution_comparison.csv", details),
    ):
        table.to_csv(reports_dir / filename, index=False)

    plot_families(fam, figures_dir)
    plot_numeric_distributions(train, test, figures_dir)
    plot_category_coverage(coverage, figures_dir)
    plot_top_services(details, figures_dir)

    (reports_dir / "WEEK03_EDA_REPORT.md").write_text(
        report_text(fam, coverage, nums, shifts, len(train), len(test)), encoding="utf-8"
    )
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_splits": ["data/processed/train_verified.csv", "data/processed/test_verified.csv"],
        "train_rows": len(train), "test_rows": len(test),
        "numeric_features": list(NUMERIC_COLUMNS),
        "category_columns": list(COVERAGE_COLUMNS),
        "rare_class_threshold_pct": 1.0,
        "display_cutoff": "Pooled train+test 99.5th percentile for plots only",
        "plot_transform": "natural log of 1+raw value",
        "statistical_methods": ["KS two-sample D", "Jensen-Shannon divergence base 2"],
        "model_fitted": False,
    }
    (reports_dir / "week03_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    train, test = load_splits(ROOT)
    generate(train, test, REPORTS, FIGURES)
    print("[PASS] WEEK 03 EDA")
    print(f"Train: {len(train):,} rows; Test: {len(test):,} rows")
    print(f"Figures: {len(list(FIGURES.glob('*.png')))} PNG files in figures/week03/")
    print("Reports: reports/week03/ (five CSVs, one Markdown report, one metadata JSON)")
    print("No Week 01/02 data or preprocessing artifacts modified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAILED] Week 03: {exc}", file=sys.stderr)
        raise SystemExit(1)
