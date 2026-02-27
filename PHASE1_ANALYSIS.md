# Phase 1 Analysis

Date: 2026-02-24

## Source Artifacts

- `results_orig/phase1_summary.json`
- `results_orig/phase1_results.json`
- `data/train_problems.json`
- `data/test_problems.json`
- `src/download_dataset.py`

## Phase 1 Metrics (Saved Run)

From `results_orig/phase1_summary.json`:

| Metric | Value |
|---|---|
| Baseline accuracy | 0.40 (40.0%) |
| With-memory accuracy | 0.48 (48.0%) |
| Absolute improvement | +0.08 (+8.0 points) |
| Relative improvement | +0.20 (+20.0%) |
| Statistically significant (95% CI) | No |
| Memory bank size (for this run) | 223 |
| Problems tested | 100 |

Computed from `results_orig/phase1_results.json`:

| Comparison | Count |
|---|---|
| Improved (wrong -> correct) | 16 |
| Regressed (correct -> wrong) | 8 |
| Unchanged | 76 |
| Avg memories retrieved per test item | 1.92 |
| Retrieval range | 0 to 2 |

## Interpretation

- The memory pipeline improved accuracy by 8 points on this run.
- The confidence intervals overlap, so this run alone does not establish statistical significance at 95% confidence.
- Net behavior was positive (more fixes than regressions: 16 vs 8).

## Dataset Scope Analysis

This experiment is **not using full MATH500**.

Why:

- `src/download_dataset.py` loads `competition_math` (or fallback `qwedsacf/competition_math`), not a dedicated MATH500 loader.
- It filters to medium difficulty (`Level 3` and `Level 4`).
- It then hard-caps to:
  - first 200 filtered examples for train
  - first 100 filtered examples for test
- It also drops records where expected answer extraction fails.

Observed local dataset files:

| File | Count | Level distribution | Type distribution |
|---|---:|---|---|
| `data/train_problems.json` | 200 | Level 3: 100, Level 4: 100 | Algebra: 200 |
| `data/test_problems.json` | 100 | Level 3: 43, Level 4: 57 | Intermediate Algebra: 100 |

Conclusion:

- Current run uses a **300-problem subset** (200 train + 100 test) derived from `competition_math`, not the full MATH500 benchmark.

## Note on Current Workspace State

- `results/phase1_summary.json` is currently missing in this workspace.
- The saved analysis above is based on `results_orig/`.
- `memory_bank/reasoning_bank.json` currently contains 263 items, which differs from the 223-item bank recorded in `results_orig/phase1_summary.json` (likely from later/incremental runs).
