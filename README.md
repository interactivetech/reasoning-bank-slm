## Project Overview

**ReasoningBank SLM** is an experiment that applies Google Research's `ReasoningBank` framework to small language models (≤3B parameters). This project tests whether the memory-based self-improvement techniques from the original ReasoningBank paper also benefit much smaller, less capable models.

### What is ReasoningBank?

ReasoningBank is a novel memory framework introduced by Google AI (September 2025) that enables LLM agents to learn continuously from their interaction history. Instead of discarding insights after each task, ReasoningBank:

1. **Distills reasoning strategies** from both successful and failed experiences
2. **Stores them as reusable memory items** with semantic embeddings  
3. **Retrieves relevant memories** during new tasks to inform decision-making
4. **Integrates new learnings back** into the memory bank, enabling self-evolution

The framework combines memory awareness with test-time scaling (MaTTS), establishing a symbiotic relationship where better memory guides more effective scaling, and abundant experiences create higher-quality memory.

### Why Small Language Models?

While ReasoningBank was demonstrated on larger models, this experiment investigates whether similar gains apply to small models (1-4B parameters). Small models have advantages but often struggle with:
- Insufficient internal knowledge retention
- Limited reasoning capabilities  
- Difficulty transferring learning across tasks

If ReasoningBank can improve small model performance, it could:
- Enable more capable reasoning with minimal compute
- Create more accessible AI for resource-constrained environments
- Demonstrate that strategic memory retrieval is more valuable than model scale alone

## Technical Implementation

### Core Components

- **`src/memory.py`**: JSON-based memory storage for reasoning strategies
- **`src/retrieval/retriever.py`**: Semantic search with answer leak protection
- **`src/extraction/extractor.py`**: LLM-powered strategy extraction from trajectories  
- **`src/llm_client.py`**: OpenAI-compatible client for llama-server/vLLM
- **`src/judge/evaluator.py`**: Dataset-aware math solution evaluation
- **`src/run_phase1.py`**: Experiment orchestration comparing baseline vs. memory-augmented performance

### Memory Schema

Each memory item contains:
```json
{
  "title": "Strategy name",
  "description": "One-sentence summary", 
  "content": "Detailed transferable strategy",
  "source_problem_id": "Origin problem",
  "success": true,
  "created_at": "ISO timestamp",
  "embedding": [0.1, 0.2, ...]
}
```

### Answer Leak Protection

Critical for fair evaluation, the retrieval system filters memories containing:
- Numeric values matching the test item's expected answer
- High similarity (>90%) to the full question text

## Experiments

### Phase 1: Does Retrieval Help?

Currently implemented and measures whether memory retrieval improves a 4B model's `competition_math` math performance.

**Methodology:**
1. Build memory bank from training set trajectories 
2. Test baseline accuracy without memory
3. Test memory-augmented accuracy with retrieval
4. Compare with statistical significance testing

**Results materialize as:**
- `results/phase1_results.json`: Complete trial records
- `results/phase1_summary.json`: Statistical analysis
- `results/phase1_accuracy.png`: Performance visualization

### Planned Phases

**Phase 2: Can It Self-Improve?**
- Harvest successful reasoning traces
- Fine-tune model on consolidated strategies
- Test on previously failed problems

**Phase 3: Does It Compound?**  
- Run multiple improvement cycles
- Measure compounding effects
- Analyze memory quality evolution

## Setup & Usage

## 🐳 Docker Setup (Custom)

```bash
docker pull verlai/verl:vllm012.dev4
cd 02192026_self_tutor/

USER_ID="$(id -u)"
GROUP_ID="$(id -g)"
CONTAINER_NAME="reasoning-bank"

# 1) create long-lived container once (re-runnable)
if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  docker run -d --gpus all --net=host --shm-size="20g" --cap-add=SYS_ADMIN \
    -v "$(pwd)/reasoning-bank-slm:/workspace/reasoning-bank-slm" \
    -v /etc/passwd:/etc/passwd:ro \
    -v /etc/group:/etc/group:ro \
    -e HOME=/workspace/reasoning-bank-slm \
    -w /workspace/reasoning-bank-slm \
    --name "$CONTAINER_NAME" \
    --entrypoint /bin/bash \
    verlai/verl:vllm012.dev4 -lc "tail -f /dev/null"
fi

docker start "$CONTAINER_NAME"

# 2) first entry as root for manual apt bootstrap
docker exec -it --user root "$CONTAINER_NAME" /bin/bash
# inside container:
apt-get update && apt-get install -y python3-venv virtualenv
mkdir /workspace/.local
chmod a+rwx /workspace/.local
chmod -R a+rwx /workspace -v
# TODO: no clear way to exit safely to keep the container in running state, usually I to Ctrl P + Q, but I am running tmux with vs code, so that doesnt work

# 3) normal entry as host user (permission-safe for mounted files)
docker exec -it --user "$USER_ID:$GROUP_ID" "$CONTAINER_NAME" /bin/bash

# python3 -m venv /workspace/R-Zero/.venv || virtualenv /workspace/R-Zero/.venv
# source /workspace/R-Zero/.venv/bin/activate
python -m pip install --upgrade pip setuptools wheel cython

# This image already includes a CUDA/PyTorch/vLLM stack
# (e.g., torch + flash_attn). Avoid reinstalling pinned GPU packages
# from requirements.txt to prevent version conflicts and source builds.
# Also skip `av` in Docker: building it from source requires FFmpeg headers
# matching the PyAV ABI (this often fails on base Ubuntu FFmpeg packages).
grep -Ev '^(av|flash_attn|torch|torchaudio|torchvision|triton|xformers|vllm|cupy-cuda12x|nvidia-[^=]+)==' \
  requirements.txt > requirements.docker.txt
PIP_PREFER_BINARY=1 python -m pip install -r requirements.docker.txt
pip install flask stopit nltk scikit-learn math-verify
export STORAGE_PATH=/workspace/storage
mkdir -p \
  "$STORAGE_PATH/evaluation" \
  "$STORAGE_PATH/models" \
  "$STORAGE_PATH/generated_question" \
  "$STORAGE_PATH/temp_results"

# for other tmux terminals:
# docker start r-zero
# docker exec -it --user "$(id -u):$(id -g)" r-zero /bin/bash
# source /workspace/R-Zero/.venv/bin/activate
# python -m pip install <missing-package>
# export STORAGE_PATH=/workspace/storage
```

### Prerequisites

1. vLLM server running Qwen3-1.7B (OpenAI-compatible API)
2. Python 3.8+ with dependencies:
   ```bash
      pip install sentence-transformers scikit-learn 

   <!-- pip install torch sentence-transformers datasets numpy pandas tqdm scikit-learn matplotlib requests -->
   ```

### Quick Start

1. **Download Data:**
   ```bash
   python src/download_dataset.py math
   ```

2. **Start Model Server:**
```bash
first basline
NOTE_FOR_AI: DO NOT CHANGE code in between ===...===
===
vllm serve Qwen/Qwen3-1.7B      --host 0.0.0.0      --port 8080      --max-model-len 4096      --served-model-name qwen3-1.7b
===
```
   ```bash
   # 4x A4000 deployment (uses model's maximum context length by default)
   CUDA_VISIBLE_DEVICES=0,1,2,3 \
   vllm serve Qwen/Qwen3-1.7B \
     --host 0.0.0.0 \
     --port 8080 \
     --tensor-parallel-size 4 \
     --gpu-memory-utilization 0.95 \
     --served-model-name qwen3-1.7b
   ```

   ```bash
   # If you want to force a specific context length instead of model max:
   # --max-model-len 32768
   ```

3. **Run Phase 1 Experiment:**
   ```bash
   export HF_TOKEN=<CHANGE>
   <!-- export RBSLM_MAX_TOKENS=4096 -->
  export RBSLM_MAX_TOKENS=16384
   export RBSLM_CHECKPOINT_EVERY=10
   python src/run_phase1.py
   ```

4. **Analyze Results:**
   ```bash
   python src/analyze_results.py
   ```

### Configuration

- **Model**: Qwen3-1.7B (or downgrade to 0.5B for testing)
- **Dataset**: qwedsacf/competition_math
- **Memory Model**: Auto-resolve order:
  1) `RBSLM_EMBEDDING_MODEL` if set
  2) local `models/embedding_model` if it exists and is non-empty
  3) fallback `sentence-transformers/all-MiniLM-L6-v2`
- **Seed Strategy**: Deterministic seeding from first N training problems

## 2026-02-24 Token-Cap Diagnostic Matrix

Purpose: find a completion token cap (`RBSLM_MAX_TOKENS`) that reduces truncation without hurting answer quality.

Keep fixed across runs:
- same model server config
- same dataset files
- same seed (`42`)
- same checkpoint frequency

Vary only:
- `RBSLM_MAX_TOKENS`

Suggested sweep:
- `512`, `768`, `1024`, `1536`, `2048`, `3072`, `4096`

### Run Protocol

```bash
cd /workspace/reasoning-bank-slm
mkdir -p results/diagnostics

for TOK in 512 768 1024 1536 2048 3072 4096; do
  echo "=== RBSLM_MAX_TOKENS=$TOK ==="

  # Ensure each run starts from a clean memory bank for apples-to-apples comparison.
  printf "[]\n" > memory_bank/reasoning_bank.json

  export RBSLM_MAX_TOKENS="$TOK"
  export RBSLM_CHECKPOINT_EVERY=10
  python src/run_phase1.py

  cp results/phase1_summary.json "results/diagnostics/phase1_summary_tok${TOK}.json"
done
```

### Compare Runs Quickly

```bash
python - <<'PY'
import json, glob, os
paths = sorted(glob.glob("results/diagnostics/phase1_summary_tok*.json"))
print("tok\tbase_acc\tmem_acc\tabs_imp\tbase_trunc\tmem_trunc")
for p in paths:
    d = json.load(open(p))
    tok = os.path.basename(p).split("tok")[1].split(".json")[0]
    print(
        f"{tok}\t"
        f"{d.get('baseline_accuracy',0):.3f}\t"
        f"{d.get('with_memory_accuracy',0):.3f}\t"
        f"{d.get('absolute_improvement',0):+.3f}\t"
        f"{d.get('baseline_truncated_rate',0):.3f}\t"
        f"{d.get('with_memory_truncated_rate',0):.3f}"
    )
PY
```

Decision rule:
- first prefer lower truncation (`baseline_truncated_rate` and `with_memory_truncated_rate`)
- then prefer higher `with_memory_accuracy`
- require non-negative `absolute_improvement` before adopting a higher token cap

## 2026-02-24 Weights & Biases Logging

This codebase now supports optional W&B logging for:
- training stage metrics and solve/extraction LLM calls
- evaluation without memory (baseline) metrics and LLM calls
- evaluation with memory metrics and LLM calls
- full final summary metrics

### Install

```bash
pip install wandb
```

### Authenticate

```bash
wandb login
```

### Run With W&B Enabled

```bash
cd /workspace/reasoning-bank-slm
export RBSLM_WANDB=1
export WANDB_API_KEY=<CHANGE>

unset RBSLM_WANDB_ENTITY
export RBSLM_WANDB_ENTITY=mendeza

export RBSLM_WANDB_PROJECT=reasoning-bank-slm
export RBSLM_WANDB_RUN_NAME=phase1_qwen3_17b
export RBSLM_WANDB_TAGS=phase1,math,retrieval
python src/run_phase1.py
```

### What Gets Captured

- step metrics:
  - training: `trajectory_success`, `num_memories_extracted`, `memory_bank_size`, truncation/finish reason
  - baseline: `success`, truncation/finish reason, used max tokens
  - with-memory: baseline metrics + `num_memories_retrieved`
- run summary:
  - all values from `results/phase1_summary.json`
- raw prompt/response logs:
  - every LLM call writes JSONL entries including prompt, system prompt, response text, finish reason, errors, and stage metadata

### Local Files (always written when run starts)

- `results/wandb_logs/llm_events.jsonl`
- `results/wandb_logs/step_metrics.jsonl`
- if `results/` is not writable, fallback: `/tmp/reasoning-bank-slm/wandb_logs/`

When `RBSLM_WANDB=1`, these files are also uploaded to W&B as run files.

## 2026-02-24 Memory Bank Reset Control

To prevent cross-run contamination, reset the memory bank at process startup:

```bash
export RBSLM_RESET_MEMORY_BANK=1
python src/run_phase1.py
```

Behavior:
- `RBSLM_RESET_MEMORY_BANK=1`: clears `memory_bank/reasoning_bank.json` at startup.
- unset or `0`: reuses existing memory bank (keeps growing across runs).

## 2026-02-24 Separate Token Budgets (Solve vs Extract)

You can now configure separate completion token budgets for:
- solving the math question
- extracting memory from the trajectory

```bash
export RBSLM_SOLVE_MAX_TOKENS=8192
export RBSLM_EXTRACT_MAX_TOKENS=8192
python src/run_phase1.py
```

Compatibility/fallback behavior:
- if `RBSLM_SOLVE_MAX_TOKENS` is unset, it falls back to `RBSLM_MAX_TOKENS`
- if `RBSLM_EXTRACT_MAX_TOKENS` is unset, it falls back to `RBSLM_MAX_TOKENS`
- if neither is set:
  - solve default is `1024`
  - extract default is `2048`

Note:
- requested completion tokens must still fit within server context:
  - `prompt_tokens + completion_tokens <= --max-model-len`
- if request exceeds server limits, client auto-retries with reduced `max_tokens`.

## 2026-02-25 Scoring Mode (Flexible vs Strict)

`run_phase1.py` now supports two scoring modes via `RBSLM_SCORING_MODE`.

- `flexible` (default): numeric-first scoring with normalized symbolic fallback.
- `strict`: prediction must include a boxed final answer (for example `\boxed{...}`), then normalized boxed comparison is used.

### Flexible Scoring (default)

```bash
# default (no env var needed)
python src/run_phase1.py

# explicit
export RBSLM_SCORING_MODE=flexible
python src/run_phase1.py
```

### Strict Scoring (boxed-answer training/eval)

```bash
export RBSLM_SCORING_MODE=strict
python src/run_phase1.py
```

Recommended use:
- use `flexible` for current baseline pipeline
- use `strict` after training the model (for example with GRPO) to reliably emit final boxed answers

### Dataset Answer Extraction Update

`src/download_dataset.py` now uses a robust boxed extractor + normalizer for MATH answers.

To regenerate datasets with the improved extraction:

```bash
python src/download_dataset.py math
```

You should see cleaner `expected_value` fields for symbolic answers (fractions, radicals, tuples), reducing malformed ground-truth strings.

## 2026-02-25 W&B Prompt/Response Tables for Validation

Validation LLM prompts/responses are now logged in two places:
- raw JSONL: `results/wandb_logs/llm_events.jsonl`
- W&B UI tables (visual):
  - `llm_events/baseline_prompts_responses`
  - `llm_events/with_memory_prompts_responses`

This lets you inspect:
- user prompt
- system prompt
- extracted memory context (with-memory runs)
- model response
- finish reason / truncation metadata

Enable with:

```bash
# 2) run phase1 with matching limits
export RBSLM_RESET_MEMORY_BANK=1
export RBSLM_SOLVE_MAX_TOKENS=16384
export  RBSLM_EXTRACT_MAX_TOKENS=16384
export RBSLM_TRAIN_LIMIT=400
export RBSLM_TEST_LIMIT=300
export RBSLM_WANDB=1
export RBSLM_WANDB_LOG_LLM_TABLES=1


python src/download_dataset.py math --train-size 400 --test-size 300


python src/run_phase1.py
```

Optional controls:

```bash
# default: 1 (log validation solve events as W&B tables)
export RBSLM_WANDB_LOG_LLM_TABLES=1

# default: 12000 chars per text cell in W&B table (0 = no truncation)
export RBSLM_WANDB_TABLE_TEXT_MAX_CHARS=12000

# default: 0 (if 1, also include training solve events in W&B table)
export RBSLM_WANDB_LOG_TRAINING_TABLE=0
```

Notes:
- table logging includes `solve_math_problem` calls only (not judge/extractor calls), so validation views stay focused.
- raw JSONL keeps the full event trace for audit/debug even when table text is truncated.

## 2026-02-26 Multi-Model Runs with Adaptive Experiment Naming

You can now switch models via env vars, and experiment naming adapts automatically.

Behavior:
- `RBSLM_MODEL_NAME` controls the `model=` value sent to the OpenAI-compatible server.
- `RBSLM_EXPERIMENT_NAME` defaults to `phase1_<model_slug>` if unset.
- If `RBSLM_WANDB_RUN_NAME` is unset, W&B run name defaults to `RBSLM_EXPERIMENT_NAME`.

Important:
- `RBSLM_MODEL_NAME` must match `--served-model-name` used in `vllm serve`.

### Example A: Qwen/Qwen3-4B

Terminal 1 (serve model):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
vllm serve Qwen/Qwen3-4B \
  --host 0.0.0.0 \
  --port 8080 \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.95 \
  --served-model-name qwen3-4b
```

Terminal 2 (run experiment):

```bash
export RBSLM_BASE_URL=http://localhost:8080/v1
export RBSLM_MODEL_NAME=qwen3-4b
unset RBSLM_WANDB_RUN_NAME
unset RBSLM_EXPERIMENT_NAME

export RBSLM_RESET_MEMORY_BANK=1
export RBSLM_TRAIN_LIMIT=400
export RBSLM_TEST_LIMIT=300
export RBSLM_WANDB=1

python src/run_phase1.py
```

### Example B: Qwen/Qwen3-8B

Terminal 1 (serve model):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
vllm serve Qwen/Qwen3-8B \
  --host 0.0.0.0 \
  --port 8080 \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.8 \
  --served-model-name qwen3-8b
```

Terminal 2 (run experiment):

```bash
export RBSLM_BASE_URL=http://localhost:8080/v1
export RBSLM_MODEL_NAME=qwen3-8b
unset RBSLM_WANDB_RUN_NAME
unset RBSLM_EXPERIMENT_NAME

export RBSLM_RESET_MEMORY_BANK=1
export RBSLM_TRAIN_LIMIT=400
export RBSLM_TEST_LIMIT=300
export RBSLM_WANDB=1

python src/run_phase1.py
```
## 02/26/2026 1.7B results:
```bash
======================================================================
PHASE 1 RESULTS
======================================================================
Baseline Accuracy:    69.00% (95% CI: [63.55%, 73.97%])
With Memory Accuracy: 78.00% (95% CI: [72.97%, 82.32%])
Absolute Improvement: +9.00%
Relative Improvement: +13.04%
Memory Bank Size:     829 items
Baseline Truncated:   13/300 (4.33%)
With Memory Truncated:8/300 (2.67%)
Baseline Incomplete+Wrong:    11
With Memory Incomplete+Wrong: 8
```

## 02/26/2026 8B results:
```bash
export RBSLM_BASE_URL=http://localhost:8080/v1
export RBSLM_MODEL_NAME=qwen3-8b
unset RBSLM_WANDB_RUN_NAME
unset RBSLM_EXPERIMENT_NAME

export RBSLM_RESET_MEMORY_BANK=1
export RBSLM_TRAIN_LIMIT=400
export RBSLM_TEST_LIMIT=300
export RBSLM_WANDB=1

python src/run_phase1.py


```
## 2026-02-27 Training Label Source Toggle (Verified vs Self-Reflection)

Phase-1 now supports configurable **training-time memory labels**:

- `verified` (default): memory extraction success/failure label comes from verified judge (`expected_value`).
- `self_reflect_strict`: label comes from model self-reflection. If self-reflection is malformed/empty/error, skip memory extraction and do not add memory for that sample.
- `self_reflect_with_fallback`: label comes from model self-reflection. If malformed/empty/error, fallback to verified label and continue extraction/add.

Environment variable:

```bash
export RBSLM_TRAIN_LABEL_MODE=verified
# allowed: verified | self_reflect_strict | self_reflect_with_fallback
```

Optional budget for reflection call:

```bash
export RBSLM_SELF_REFLECT_MAX_TOKENS=256
```

Important:
- **Default remains `verified`** to avoid self-judge noise.
- Baseline/with-memory test accuracy, CI, and McNemar are still computed with verified evaluation in all modes.
- If mode is invalid, code prints a warning and falls back to `verified`.

### Run with Verified Labels (default)

```bash
export RBSLM_TRAIN_LABEL_MODE=verified
python src/run_phase1.py
```

### Run with Self-Reflection Strict

```bash
export RBSLM_TRAIN_LABEL_MODE=self_reflect_strict
export RBSLM_SELF_REFLECT_MAX_TOKENS=256
python src/run_phase1.py
```

### Run with Self-Reflection + Verified Fallback

```bash
export RBSLM_TRAIN_LABEL_MODE=self_reflect_with_fallback
export RBSLM_SELF_REFLECT_MAX_TOKENS=256
python src/run_phase1.py
```

Suggested analysis:
- compare memory composition (success/failure memories, skipped extractions)
- compare final paired metrics (McNemar improved/regressed/p-value)
- compare with the same dataset split, seed, and model for fair A/B

## Key Findings (OLD)

**Phase 1 Performance (Qwen3-1.7B on MATH Level 3-4):**
- Baseline accuracy: 40.0%
- Memory-augmented accuracy: 48.0%  
- Absolute improvement: +8.0%
- Relative improvement: +20.0%
- Statistical significance: Not statistically significant at 95% CI (overlapping intervals)
- **Net effect: 16 improvements, 8 regressions (+8 problems solved)**

**Memory Quality Analysis:**
- Total memories accumulated: 223 items (from 100 training problems)
- Success-based memories: 211 (94.6%)
- Failure-based memories: 12 (5.4%)
- Problems tested: 100
- Memory bank scaling effect: Larger memory banks correlate with greater improvements
  - 10 memories → +2% (0 regressions)
  - 40 memories → +4% (0 regressions)
  - 223 memories → +8% (8 regressions)

**Key Insight:** Smaller models benefit more from memory assistance. The 1.7B model showed 20% relative improvement, demonstrating that memory-based retrieval helps models punch above their weight class on challenging reasoning tasks.

## Artifacts & Results

- `memory_bank/reasoning_bank.json`: Complete memory collection
- `results/`: Statistical analysis and visualizations  
- `logs/`: Experimental logs and debugging output
- `data/`: Processed GSM8K datasets

## Success Criteria

**Phase 1 Success:**
- Memory retrieval improves accuracy by >3%
- Improvements are statistically significant (95% CI)
- No evidence of answer leakage artifacts

**Overall Success:**  
- Small models achieve ReasoningBank-reported gains
- Improvements compound across multiple cycles
- Cross-domain strategy transfer demonstrated

## Related Work

- **ReasoningBank paper**: [arXiv:2509.25140](https://arxiv.org/abs/2509.25140) 
- **qwedsacf/competition_math Dataset**: [Hugging Face](https://huggingface.co/datasets/qwedsacf/competition_math)
- **Qwen Models**: [Hugging Face Collection](https://huggingface.co/collections/Qwen)


## License

MIT License - See repository for details.
