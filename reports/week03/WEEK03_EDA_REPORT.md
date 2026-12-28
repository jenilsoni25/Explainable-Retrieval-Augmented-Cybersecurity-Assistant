# Week 03 — NSL-KDD EDA, Imbalance and Train/Test Distribution Audit

## Scope and data
- **Train:** 125,973 rows; **Test:** 22,544 rows.
- Inputs: `data/processed/train_verified.csv` and `test_verified.csv` from Week 01.
- Raw/unscaled `duration`, `src_bytes`, `dst_bytes`, and derived `total_bytes` examined. No preprocessing refit or model training performed.
- Visuals are saved as PNG under `figures/week03/`; numerical evidence under `reports/week03/`.

## Attack-family counts and imbalance
| Family | Train count (share) | Test count (share) | Test − train |
|---|---:|---:|---:|
| Normal | 67,343 (53.458%) | 9,711 (43.076%) | -10.383 pp |
| DoS | 45,927 (36.458%) | 7,460 (33.091%) | -3.367 pp |
| Probe | 11,656 (9.253%) | 2,421 (10.739%) | +1.486 pp |
| R2L | 995 (0.790%) | 2,885 (12.797%) | +12.007 pp |
| U2R | 52 (0.041%) | 67 (0.297%) | +0.256 pp |

**Rare-class convention:** A family with under 1% share in either partition is flagged as rare. R2L (train 0.790%; test 12.797%), U2R (train 0.041%; test 0.297%).

**Notable shift:** R2L changes from 0.790% in training to 12.797% in testing (+12.007 percentage points).

## Categorical coverage and distribution differences
| Column | Train unique | Test unique | Train-only categories | Test-only categories | Affected test rows | JS divergence (bits) |
|---|---:|---:|---:|---:|---:|---:|
| `protocol_type` | 3 | 3 | 0 | 0 | 0 | 0.0014 |
| `service` | 70 | 64 | 6 | 0 | 0 | 0.0676 |
| `flag` | 11 | 11 | 0 | 0 | 0 | 0.0568 |
| `attack_name` | 23 | 38 | 2 | 17 | 3,750 | 0.1622 |

- `attack_name` is **a target label**, not a model input. It has 17 test-only attack names across 3,750 test rows (16.63%).
- The largest measured categorical JS divergence across the audited categories is in `attack_name` (0.1622 bits). The `attack_name` row is a target-label distribution, not a predictor distribution.
- **Category coverage and category frequencies are different:** No test-only predictor category does not imply identical frequency distributions.

## Numeric distribution comparison
| Feature | KS D | Train median | Test median | Train p99 | Test p99 |
|---|---:|---:|---:|---:|---:|
| `duration` | 0.0769 | 0.00 | 0.00 | 9,590.56 | 7,589.57 |
| `src_bytes` | 0.0817 | 44.00 | 54.00 | 54,540.00 | 283,618.00 |
| `dst_bytes` | 0.1241 | 0.00 | 46.00 | 25,519.00 | 26,032.04 |
| `total_bytes` | 0.1288 | 118.00 | 181.00 | 62,854.00 | 283,618.00 |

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
