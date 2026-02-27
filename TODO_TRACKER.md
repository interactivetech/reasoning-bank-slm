# TODO Tracker

Date created: 2026-02-24

## 2026-02-24 Backlog

1. Add configurable memory bank path
- Status: `todo`
- Goal: support per-run isolation with `RBSLM_MEMORY_BANK_PATH`.
- Notes: avoid cross-experiment contamination without manual file resets.

2. Add optional memory-bank pruning/dedup
- Status: `todo`
- Goal: reduce noisy/redundant memories and improve retrieval quality over long runs.
- Notes: candidates include similarity-threshold dedup, age-based pruning, and success-weighted retention.

3. Implement concurrent evaluation path
- Status: `todo`
- Goal: faster baseline + with-memory stages via bounded concurrency.
- Notes: keep sequential path unchanged; track in `CONCURRENCY_IMPLEMENTATION_PLAN.md`.

4. Add stricter prompt/answer formatting controls
- Status: `todo`
- Goal: reduce truncation-related answer parsing errors.
- Notes: enforce concise output and robust stop conditions.

5. Add experiment manifest per run
- Status: `todo`
- Goal: save all run-time env/config knobs (server + client + dataset + memory settings) for reproducibility.
- Notes: write to `results/manifest_<timestamp>.json`.
