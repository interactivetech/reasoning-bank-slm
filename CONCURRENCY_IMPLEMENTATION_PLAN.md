# Concurrency Implementation Plan

Date: 2026-02-24

## Goal

Speed up Phase 1 runtime by adding bounded concurrency for model requests while preserving current behavior and maintaining rollback safety.

## Non-Goals

- Do not replace or modify existing `LlamaServerClient` behavior as the default path.
- Do not remove existing sequential scripts/classes.
- Do not change dataset semantics, judging logic, or memory schema unless explicitly required.

## Design Constraint (Rollback-Safe)

All concurrent behavior will live in new classes/files. Existing classes remain available and unchanged as fallback.

## Proposed New Components

1. `src/llm_client_concurrent.py`
- Add `ConcurrentVLLMClient` (new class).
- Use async HTTP (or threadpool-wrapped sync OpenAI client) with bounded concurrency.
- Keep response payload shape aligned with current `solve_math_problem()` output:
  - `reasoning`, `answer`, `full_response`
  - `finish_reason`, `response_truncated`, `requested_max_tokens`, `used_max_tokens`, `retried`, `response_error`

2. `src/run_phase1_concurrent.py`
- Add `Phase1ConcurrentExperiment` (new class/script).
- Reuse existing `MathJudge`, `MemoryExtractor`, `MemoryRetriever`, and `ReasoningBank`.
- Run baseline and with-memory stages concurrently with deterministic indexing.
- Serialize aggregation/checkpoint writes via a single collector to avoid race conditions.

3. `src/concurrency.py` (or `src/utils/concurrency.py`)
- Shared utilities:
  - bounded worker pool/semaphore
  - ordered result collection
  - retry wrapper with backoff

4. Optional: `src/retrieval/retriever_concurrent.py`
- Only needed if we want thread-safe or precomputed embedding access separate from current retriever.
- Preferred first pass: precompute embeddings once before concurrent eval and continue using current retriever read path.

## Execution Plan

## Phase 0: Baseline Profiling

1. Measure current phase timings:
- training memory-build duration
- baseline eval duration
- with-memory eval duration

2. Capture current quality metrics:
- accuracy metrics
- truncation/incomplete metrics
- checkpoint outputs

Deliverable:
- `results/concurrency_baseline_profile.json` (new artifact)

## Phase 1: Concurrent Client (No Runner Changes Yet)

1. Implement `ConcurrentVLLMClient` with:
- configurable `max_in_flight`
- request timeout and retry policy
- structured metadata return matching existing fields

2. Add simple smoke test script:
- `scripts/test_concurrent_client.py`
- verifies N parallel prompts return valid shape

Deliverable:
- parallel client works independently from existing experiment pipeline.

## Phase 2: Concurrent Baseline Evaluation

1. Implement baseline stage in `run_phase1_concurrent.py`:
- submit all selected test items (bounded concurrency)
- evaluate each result with existing judge
- preserve deterministic ordering by `problem` index

2. Keep checkpointing:
- periodic checkpoint snapshots identical to current naming convention, with `_concurrent` suffix to avoid collisions.

Deliverable:
- baseline stage runtime improvement with equivalent output schema.

## Phase 3: Concurrent With-Memory Evaluation

1. Precompute any missing memory embeddings once before dispatch.
2. For each test problem, run:
- retrieval
- prompt formatting
- model solve
- judge evaluation

3. Ensure memory bank is treated as read-only during with-memory evaluation.

Deliverable:
- full concurrent evaluation path (baseline + with-memory).

## Phase 4: Optional Concurrent Training Memory Build

1. Parallelize solve/evaluate/extract for training items.
2. Queue extracted memory items and persist via single writer to avoid JSON write races.
3. Keep `ReasoningBank` write path serialized.

Deliverable:
- optional faster training-stage memory construction.

## Phase 5: Validation and Rollout

1. Compare sequential vs concurrent outputs:
- accuracy deltas
- truncation/error deltas
- memory counts and schema checks

2. Report throughput gains:
- wall-clock speedup per stage
- GPU utilization trends

3. Keep both execution paths:
- sequential: `python src/run_phase1.py`
- concurrent: `python src/run_phase1_concurrent.py`

Rollback:
- revert to sequential command with zero code changes.

## Config Surface (Proposed)

- `RBSLM_CONCURRENCY` (default: `8`)
- `RBSLM_CONCURRENCY_BASELINE` (optional override)
- `RBSLM_CONCURRENCY_WITH_MEMORY` (optional override)
- `RBSLM_TIMEOUT_S` (default: `120`)
- `RBSLM_MAX_RETRIES` (default: `2`)
- `RBSLM_BACKOFF_MS` (default: `300`)

## Risks and Mitigations

1. Rate/overload on vLLM server
- Mitigation: bounded concurrency + retry with jitter + timeout guard.

2. Non-deterministic output ordering
- Mitigation: index-based result collation before persistence.

3. Race conditions writing checkpoints/results
- Mitigation: single writer pattern for all file outputs.

4. Embedding race or repeated expensive embedding
- Mitigation: precompute embeddings once before with-memory dispatch.

5. Debug complexity
- Mitigation: structured per-item logs with request id and stage.

## Acceptance Criteria

1. Existing sequential pipeline remains unchanged and runnable.
2. Concurrent pipeline is a separate script/class path.
3. Result JSON schemas are backward compatible.
4. End-to-end runtime reduction of at least 30% on your 4xA4000 setup.
5. Accuracy delta between sequential and concurrent runs is within expected stochastic variance.

## 2026-02-24 Diagram Addendum

### Current Sequential Flow (as implemented)

```mermaid
sequenceDiagram
    autonumber
    participant Runner as run_phase1.py
    participant Bank as ReasoningBank
    participant Ret as MemoryRetriever
    participant LLM as LlamaServerClient -> vLLM
    participant Judge as MathJudge
    participant Ext as MemoryExtractor

    Note over Runner,Bank: Phase A - Build memory bank from train set
    loop For each training problem
        Runner->>LLM: solve_math_problem(question)
        LLM-->>Runner: reasoning, answer, finish_reason
        Runner->>Judge: evaluate_with_reasoning(answer, expected)
        Judge-->>Runner: success/failure
        Runner->>Ext: extract_from_trajectory(question, reasoning, success)
        Ext->>LLM: generate memory extraction text
        LLM-->>Ext: MEMORY blocks
        Ext-->>Runner: List[MemoryItem]
        Runner->>Bank: add_memories(memories)
        Bank-->>Runner: persisted to reasoning_bank.json
    end

    Note over Runner,Judge: Phase B - Baseline test (no retrieval, no memory writes)
    loop For each test problem (baseline)
        Runner->>LLM: solve_math_problem(question)
        LLM-->>Runner: answer
        Runner->>Judge: evaluate_with_reasoning(answer, expected)
        Judge-->>Runner: success/failure
    end

    Note over Runner,Ret: Phase C - With-memory test
    loop For each test problem (with memory)
        Runner->>Ret: retrieve(question, bank_memories, expected)
        Ret-->>Runner: top-k memories
        Runner->>LLM: solve_math_problem(question + memory_context)
        LLM-->>Runner: answer
        Runner->>Judge: evaluate_with_reasoning(answer, expected)
        Judge-->>Runner: success/failure
    end
```

### Proposed Concurrent Flow (new classes, rollback-safe)

```mermaid
sequenceDiagram
    autonumber
    participant CR as run_phase1_concurrent.py
    participant Disp as Concurrency Dispatcher
    participant W as Worker[i]
    participant Ret as MemoryRetriever
    participant CLLM as ConcurrentVLLMClient
    participant Judge as MathJudge
    participant Collect as Result Collector
    participant Bank as ReasoningBank

    Note over CR,Bank: Optional train stage remains serialized in v1 (or queued writer if parallelized later)

    Note over CR,Ret: Pre-step for with-memory phase
    CR->>Ret: precompute missing memory embeddings (once)
    Ret-->>CR: embeddings ready

    Note over CR,Collect: Submit bounded concurrent tasks (baseline or with-memory)
    CR->>Disp: enqueue test problems (indexed)
    loop Up to N in-flight
        Disp->>W: assign problem[index]
        alt with-memory phase
            W->>Ret: retrieve(question, bank_memories, expected)
            Ret-->>W: top-k memories
        end
        W->>CLLM: solve(question [+ memory_context])
        CLLM-->>W: answer + finish_reason + metadata
        W->>Judge: evaluate_with_reasoning(answer, expected)
        Judge-->>W: success/failure
        W-->>Collect: result(indexed payload)
    end

    Collect->>Collect: reorder by original index
    Collect->>CR: batch-safe append to results + periodic checkpoints
    CR->>CR: write phase1_results/summary (concurrent path files)
```

## 2026-02-24 Revision: Concurrency Core + Memory-Aware TTS Extension

This revision separates the plan into two layers:
- Layer 1: concurrency core (must stand on its own)
- Layer 2: memory-aware test-time scaling extension (built on Layer 1)

### Part 1: Concurrency Core Plan (Foundation)

Goal:
- Increase throughput with deterministic concurrent execution while preserving iterative training behavior.

Constraints:
- Keep `run_phase1.py` and existing classes unchanged for rollback safety.
- Implement new concurrent path in separate files/classes only.
- Use separate checkpoint/result outputs with `_concurrent` suffix.

Core training rule (iterative semantics preserved):
- Process training in deterministic micro-batches `K` (`K in {4, 8, 16}`).
- Within each micro-batch: solve/evaluate/extract concurrently.
- After each micro-batch: merge outputs by original index and serialize memory commits.
- Start next micro-batch only after commits complete so newly added memory can influence later items.

Concurrency scaffolding contracts (to make TTS extension easy):
- `ConcurrentVLLMClient` returns structured response metadata (finish reason, token stats, request id).
- Runner exposes a trajectory record schema reusable by scaling (`prompt`, `response`, `judge`, `memory_candidates`).
- Curation entrypoint accepts multiple trajectory candidates, even when current caller provides only one.
- Retrieval context builder remains a standalone function so scaling modes can reuse it unchanged.

Planned additive components:
- `src/llm_client_concurrent.py`
- `src/run_phase1_concurrent.py`
- `src/concurrency/executor.py`
- `src/concurrency/ordering.py`
- `src/concurrency/checkpointing.py`

Concurrency phases:
- Phase A: deterministic concurrent execution + ordered aggregation.
- Phase B: iterative concurrent training with serialized memory commits.
- Phase C: concurrent baseline and with-memory evaluation paths.
- Phase D: ramp `K=4 -> K=8 -> K=16` with quality/throughput validation.

### Part 2: Memory-Aware TTS Extension Plan (Built on Core)

Goal:
- Add ReasoningBank memory-aware test-time scaling without redesigning the concurrency core.

Modes:
- Parallel scaling (`k = number of trajectories`): generate `k` diverse trajectories for the same query under retrieved memory guidance, apply self-contrast, and curate from consensus/high-confidence patterns.
- Sequential scaling (`k = number of refinement steps`): iteratively refine a single trajectory, capture intermediate notes/critiques, and curate from both intermediate and final reasoning.
- Hybrid mode: parallel generation first, then sequential refinement on selected candidate(s).

Planned additive components:
- `src/scaling/parallel_scaler.py`
- `src/scaling/sequential_scaler.py`
- `src/scaling/hybrid_scaler.py`
- `src/scaling/curation.py`

Extension phases:
- Phase E: implement parallel scaling pipeline and curation.
- Phase F: implement sequential refinement pipeline and curation.
- Phase G: optional hybrid pipeline and side-by-side comparison.

### Configuration Updates (Proposed)

Concurrency:
- `RBSLM_CONCURRENCY_TRAIN=4`
- `RBSLM_CONCURRENCY_BASELINE=4`
- `RBSLM_CONCURRENCY_WITH_MEMORY=4`
- `RBSLM_CONCURRENCY_LADDER=4,8,16`

Scaling:
- `RBSLM_SCALING_MODE=none|parallel|sequential|hybrid`
- `RBSLM_SCALING_K_PARALLEL=4`
- `RBSLM_SCALING_K_SEQUENTIAL=4`
- `RBSLM_PARALLEL_TEMPERATURES=0.2,0.4,0.6,0.8`
- `RBSLM_CURATION_MIN_SUPPORT=2`

### Data/Logging Extensions (Planned)

Record metadata needed for both concurrency and scaling analysis:
- `scaling_mode`
- `scaling_k`
- `trajectory_id`
- `refinement_step`
- `curation_support`
- `source_query_id`
- `worker_id`
- `micro_batch_id`

### Acceptance Criteria (Updated)

1. Sequential path remains unchanged and runnable.
2. Concurrency core works independently of scaling features.
3. Iterative training semantics are preserved under concurrent execution.
4. Scaling modes are selectable via config without changing concurrency core code.
5. Deterministic ordering holds for repeated runs with fixed seeds.
6. At least one of `K=8` or `K=16` improves throughput without unacceptable quality drop.

### Remaining Decision

Preferred concurrency backend:
- `threadpool` (recommended for deterministic-first rollout)
- `asyncio` (phase-2 optimization path)
