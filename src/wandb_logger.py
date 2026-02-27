import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


class WandbRunLogger:
    """Optional Weights & Biases logger with local JSONL fallback artifacts."""

    def __init__(self, results_dir: Path, config: Optional[Dict[str, Any]] = None):
        self.enabled = os.getenv("RBSLM_WANDB", "0") == "1"
        self.results_dir = results_dir
        preferred_log_dir = self.results_dir / "wandb_logs"
        self.log_dir = self._ensure_log_dir(preferred_log_dir)

        self.llm_events_path = self.log_dir / "llm_events.jsonl"
        self.step_metrics_path = self.log_dir / "step_metrics.jsonl"
        self.log_llm_tables = os.getenv("RBSLM_WANDB_LOG_LLM_TABLES", "1") == "1"
        self.include_training_in_llm_tables = os.getenv("RBSLM_WANDB_LOG_TRAINING_TABLE", "0") == "1"
        self.table_text_max_chars = max(0, int(os.getenv("RBSLM_WANDB_TABLE_TEXT_MAX_CHARS", "12000")))
        self._wandb = None
        self._llm_table_rows = {
            "baseline": [],
            "with_memory": [],
        }
        if self.include_training_in_llm_tables:
            self._llm_table_rows["training"] = []

        # Start a fresh local trace per experiment run.
        self._llm_events_file = self.llm_events_path.open("w")
        self._step_metrics_file = self.step_metrics_path.open("w")
        self._run = None

        if not self.enabled:
            return

        try:
            import wandb  # type: ignore
            self._wandb = wandb
        except Exception as e:
            print(f"[wandb] disabled: failed to import wandb ({e})")
            self.enabled = False
            return

        project = os.getenv("RBSLM_WANDB_PROJECT", "reasoning-bank-slm")
        entity = os.getenv("RBSLM_WANDB_ENTITY") or None
        run_name = os.getenv("RBSLM_WANDB_RUN_NAME") or self._default_run_name(config)
        tags = [
            t.strip()
            for t in os.getenv("RBSLM_WANDB_TAGS", "phase1,reasoning-bank").split(",")
            if t.strip()
        ]

        try:
            self._run = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                tags=tags,
                config=config or {},
            )
            print(f"[wandb] enabled: project={project} run={self._run.name}")
        except Exception as e:
            # If entity is invalid, retry without entity to use logged-in default account/team.
            if entity:
                try:
                    print(
                        "[wandb] init failed with entity "
                        f"'{entity}', retrying without entity. error={e}"
                    )
                    self._run = wandb.init(
                        project=project,
                        entity=None,
                        name=run_name,
                        tags=tags,
                        config=config or {},
                    )
                    print(
                        "[wandb] enabled after retry: "
                        f"project={project} run={self._run.name}"
                    )
                    return
                except Exception as retry_error:
                    e = retry_error

            # Fail open: keep local JSONL logging so experiments still complete.
            self.enabled = False
            self._run = None
            print(
                "[wandb] disabled: init failed "
                f"(project={project}, entity={entity}). error={e}"
            )

    def log_llm_event(self, stage: str, call_type: str, event: Dict[str, Any]):
        payload = {
            "ts": datetime.now().isoformat(),
            "stage": stage,
            "call_type": call_type,
            **event,
        }
        self._append_jsonl(self._llm_events_file, payload)
        self._collect_llm_table_row(payload)

    def log_step_metric(self, stage: str, step: int, metrics: Dict[str, Any]):
        payload = {
            "ts": datetime.now().isoformat(),
            "stage": stage,
            "step": step,
            **metrics,
        }
        self._append_jsonl(self._step_metrics_file, payload)

        if self.enabled and self._run is not None:
            prefixed = {f"{stage}/{k}": v for k, v in metrics.items()}
            self._run.log(prefixed, step=step)

    def log_summary(self, summary: Dict[str, Any]):
        if self.enabled and self._run is not None:
            self._run.summary.update(summary)

    def finish(self):
        self._llm_events_file.close()
        self._step_metrics_file.close()

        if self.enabled and self._run is not None:
            self._flush_llm_tables_to_wandb()
            # Upload raw event logs as run artifacts for full prompt/response auditability.
            self._run.save(str(self.llm_events_path))
            self._run.save(str(self.step_metrics_path))
            self._run.finish()

    @staticmethod
    def _append_jsonl(handle, payload: Dict[str, Any]):
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()

    def _collect_llm_table_row(self, payload: Dict[str, Any]):
        if not (self.enabled and self._run is not None and self.log_llm_tables):
            return

        stage = str(payload.get("stage", "unknown"))
        if stage not in self._llm_table_rows:
            return

        # Keep tables focused on problem-solving turns only.
        if str(payload.get("call_type", "")) != "solve_math_problem":
            return

        system_prompt = payload.get("system_prompt") or ""
        prompt = payload.get("prompt") or ""
        response_text = payload.get("response_text") or ""
        base_system_prompt, memory_context = self._split_memory_context(system_prompt)

        retrieved_titles = payload.get("retrieved_memory_titles") or []
        if not isinstance(retrieved_titles, list):
            retrieved_titles = [str(retrieved_titles)]

        row = [
            payload.get("ts", ""),
            stage,
            payload.get("mode", ""),
            payload.get("problem_id", ""),
            payload.get("step", ""),
            payload.get("call_type", ""),
            payload.get("finish_reason", ""),
            payload.get("response_error", ""),
            payload.get("requested_max_tokens", ""),
            payload.get("used_max_tokens", ""),
            payload.get("response_length_chars", 0),
            payload.get("response_length_words", 0),
            int(str(payload.get("finish_reason", "")) == "length"),
            ", ".join(str(x) for x in retrieved_titles),
            payload.get("num_memories_retrieved", 0),
            self._truncate_text(base_system_prompt),
            self._truncate_text(prompt),
            self._truncate_text(memory_context),
            self._truncate_text(response_text),
        ]
        self._llm_table_rows[stage].append(row)

    def _flush_llm_tables_to_wandb(self):
        if self._wandb is None:
            return

        columns = [
            "ts",
            "stage",
            "mode",
            "problem_id",
            "step",
            "call_type",
            "finish_reason",
            "response_error",
            "requested_max_tokens",
            "used_max_tokens",
            "response_length_chars",
            "response_length_words",
            "response_truncated",
            "retrieved_memory_titles",
            "num_memories_retrieved",
            "system_prompt",
            "prompt",
            "memory_context",
            "response_text",
        ]
        for stage, rows in self._llm_table_rows.items():
            if not rows:
                continue
            table = self._wandb.Table(columns=columns, data=rows)
            self._run.log({f"llm_events/{stage}_prompts_responses": table})

    def _split_memory_context(self, system_prompt: str):
        marker = "## Past Strategy Hints:"
        if marker not in system_prompt:
            return system_prompt, ""
        head, tail = system_prompt.split(marker, 1)
        return head.strip(), f"{marker}{tail}".strip()

    def _truncate_text(self, text: str):
        if self.table_text_max_chars <= 0 or len(text) <= self.table_text_max_chars:
            return text
        return (
            text[: self.table_text_max_chars]
            + f"\n...[truncated to {self.table_text_max_chars} chars for W&B table]"
        )

    def _default_run_name(self, config: Optional[Dict[str, Any]]) -> str:
        cfg = config or {}
        explicit_name = str(cfg.get("experiment_name", "")).strip()
        if explicit_name:
            return explicit_name

        model_name = str(cfg.get("model_name", "model")).strip().lower()
        model_slug = re.sub(r"[^a-z0-9]+", "-", model_name).strip("-") or "model"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"phase1_{model_slug}_{timestamp}"

    @staticmethod
    def _ensure_log_dir(preferred: Path) -> Path:
        try:
            preferred.mkdir(parents=True, exist_ok=True)
            return preferred
        except Exception as e:
            fallback = Path("/tmp/reasoning-bank-slm/wandb_logs")
            fallback.mkdir(parents=True, exist_ok=True)
            print(f"[wandb] warning: cannot use '{preferred}' ({e}); using '{fallback}'")
            return fallback
