# Memory-Aware Test-Time Scaling Plan

Date: 2026-02-24
Scope: ReasoningBank memory-aware test-time scaling only (separate from concurrency core work).

## Goal

Implement memory-aware test-time scaling (TTS) with low implementation risk:
- Parallel scaling: multiple trajectories for one query + self-contrast.
- Sequential scaling: iterative refinement steps for one query.
- Hybrid scaling: optional parallel then refinement.

Primary requirement:
- First implementation must run correctly in sequential execution (no concurrency dependency).

## Why Separate This From Concurrency

Concurrency and TTS are both complex. Combining both in one implementation pass increases failure/debug cost.

Safe strategy:
1. Build TTS logic first in deterministic sequential mode.
2. Validate quality and curation behavior.
3. Add optional concurrency acceleration later without changing core TTS logic.

## Non-Goals (Initial Version)

- No mandatory threaded/async execution.
- No replacement of existing `run_phase1.py`.
- No schema-breaking change to existing memory bank format.

## Functional Requirements

1. Scaling mode selection by config:
- `none`
- `parallel`
- `sequential`
- `hybrid`

2. Parallel scaling behavior:
- Retrieve memory for a query once.
- Generate `k` trajectories (diversity controlled by temperature/top_p seed schedule).
- Run self-contrast/consensus across trajectories.
- Produce curated memory candidates from consistent, transferable reasoning signals.

3. Sequential scaling behavior:
- Generate initial trajectory.
- Run `k` refinement iterations.
- Capture intermediate critique/refinement notes.
- Curate memory candidates from both intermediate notes and final trajectory.

4. Hybrid behavior:
- Run parallel scaling.
- Select best/consensus trajectory.
- Run sequential refinements on selected trajectory.

5. Traceability:
- Each memory candidate should retain source metadata (query id, mode, step/trajectory id).

## Proposed Files (Additive)

- `src/scaling/scaling_config.py`
- `src/scaling/parallel_scaler.py`
- `src/scaling/sequential_scaler.py`
- `src/scaling/hybrid_scaler.py`
- `src/scaling/self_contrast.py`
- `src/scaling/curation.py`
- `src/scaling/types.py`

Integration points (minimal changes):
- `src/run_phase1.py`: add mode-aware call path (guarded by env/config).
- `src/extraction/extractor.py`: reuse parsing; add optional parser utility import if needed.

## Execution Design (Sequential-First)

### A. Parallel Scaling (logic-first, sequential execution)

For one query:
1. Retrieve top-k memories for context.
2. Generate trajectory `t_1 ... t_k` in a simple loop.
3. Judge each trajectory.
4. Compare trajectories for agreement and stable reasoning steps.
5. Curate memories from high-support patterns.

Note:
- Even though this is called "parallel scaling", initial implementation can execute trajectories sequentially while preserving the same algorithmic behavior.

### B. Sequential Scaling

For one query:
1. Generate initial attempt.
2. For refinement step `r in [1..k]`:
- critique previous attempt
- revise answer/reasoning
- capture refinement note
3. Judge final attempt and optionally intermediate attempts.
4. Curate memories from refinement chain.

### C. Hybrid Scaling

1. Run parallel scaling (A).
2. Select top candidate by judge + consensus.
3. Run sequential refinement (B) on selected candidate.
4. Curate final memories.

## Curation Rules (Initial)

- Deduplicate by normalized title/content similarity.
- Prefer candidates with higher support count.
- Filter low-transferability, problem-specific phrasing.
- Keep provenance metadata:
- `scaling_mode`
- `scaling_k`
- `trajectory_id`
- `refinement_step`
- `source_query_id`
- `support_count`

## Configuration (Proposed)

- `RBSLM_SCALING_MODE=none|parallel|sequential|hybrid`
- `RBSLM_SCALING_K_PARALLEL=4`
- `RBSLM_SCALING_K_SEQUENTIAL=4`
- `RBSLM_PARALLEL_TEMPERATURES=0.2,0.4,0.6,0.8`
- `RBSLM_CURATION_MIN_SUPPORT=2`
- `RBSLM_SCALING_ENABLE=false|true`

Optional later:
- `RBSLM_SCALING_PARALLEL_EXECUTION=false|true` (enable concurrent execution after logic is stable).

## Logging and Evaluation

Add structured logs for scaling runs:
- mode, k, query id
- per-trajectory finish reason and response length
- per-refinement finish reason and response length
- curation support score
- final selected answer/accuracy

Evaluation comparisons:
1. Baseline (no scaling)
2. Memory-only (current with-memory path)
3. Parallel scaling
4. Sequential scaling
5. Hybrid scaling

## Rollout Plan

### Phase 1: Config + Types
- Add scaling config and typed payloads.

### Phase 2: Parallel Scaling (Sequential Execution)
- Implement trajectory generation loop + self-contrast + curation hooks.

### Phase 3: Sequential Scaling
- Implement refinement loop + intermediate-note curation.

### Phase 4: Hybrid
- Compose parallel + sequential in one pipeline.

### Phase 5: Metrics + Validation
- Add logs, run A/B comparisons, confirm deterministic behavior with fixed seeds.

### Phase 6: Optional Concurrency Acceleration
- Add execution backend only after Phases 1-5 are stable.
- Keep identical input/output contracts for zero-logic-change acceleration.

## Acceptance Criteria

1. All scaling modes run with sequential execution.
2. Memory curation includes provenance metadata for traceability.
3. Results are reproducible under fixed seed/config.
4. Scaling can be enabled/disabled entirely by config.
5. Existing non-scaling path remains unchanged and usable.

## Risks and Mitigations

Risk: noisy trajectories reduce memory quality.
Mitigation: support threshold + dedup + transferability filters.

Risk: token cost increases with scaling factor `k`.
Mitigation: start with small `k` (2-4), measure quality/cost curve.

Risk: mode complexity makes debugging difficult.
Mitigation: implement one mode at a time with standardized trajectory schema/logs.

## Open Decisions

1. Self-contrast scoring method:
- simple majority/overlap first, or judge-based ranking from start.

2. Memory write policy:
- write only from successful final outcomes, or include informative failures with tags.

3. Default `k` values:
- keep conservative defaults (`k=4`) or tune by model size/context budget.
