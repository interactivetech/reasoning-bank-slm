# src/run_phase1.py
import json
import os
from pathlib import Path
from tqdm import tqdm
import sys

from llm_client import LlamaServerClient
from memory import ReasoningBank, MemoryItem
from retrieval.retriever import MemoryRetriever
from judge.evaluator import MathJudge
from extraction.extractor import MemoryExtractor
from wandb_logger import WandbRunLogger

class Phase1Experiment:
    """Phase 1: Does retrieval help?"""
    
    def __init__(self, random_seed: int = 42):
        self.llm = LlamaServerClient()
        self.memory_bank = ReasoningBank()
        self.retriever = MemoryRetriever()
        self.judge = MathJudge(self.llm)
        self.extractor = MemoryExtractor(self.llm)
        
        self.random_seed = random_seed
        
        self.results = {
            'baseline': [],
            'with_memory': []
        }
        model_slug = self._slugify(self.llm.model_name)
        self.experiment_name = os.getenv('RBSLM_EXPERIMENT_NAME', f'phase1_{model_slug}')
        self.project_root = Path(__file__).resolve().parent.parent
        self.results_dir = self.project_root / 'results'
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_every = max(0, int(os.getenv('RBSLM_CHECKPOINT_EVERY', '10')))
        self.train_limit = int(os.getenv('RBSLM_TRAIN_LIMIT', '400'))
        self.test_limit = int(os.getenv('RBSLM_TEST_LIMIT', '300'))
        self.train_label_mode = self._resolve_train_label_mode(
            os.getenv('RBSLM_TRAIN_LABEL_MODE', 'verified')
        )
        self.reset_memory_bank = os.getenv('RBSLM_RESET_MEMORY_BANK', '0') == '1'
        if self.reset_memory_bank:
            previous_size = len(self.memory_bank)
            self.memory_bank.clear()
            print(f"[config] reset memory bank at startup (cleared {previous_size} items)")
        self.wandb_logger = WandbRunLogger(
            results_dir=self.results_dir,
            config={
                "experiment_name": self.experiment_name,
                "model_name": self.llm.model_name,
                "base_url": self.llm.base_url,
                "solve_max_tokens": self.llm.solve_max_tokens,
                "extract_max_tokens": self.extractor.extract_max_tokens,
                "self_reflect_max_tokens": self.llm.self_reflect_max_tokens,
                "train_label_mode": self.train_label_mode,
                "random_seed": self.random_seed,
                "checkpoint_every": self.checkpoint_every,
                "reset_memory_bank": self.reset_memory_bank,
                "scoring_mode": self.judge.scoring_mode,
                "train_limit": self.train_limit,
                "test_limit": self.test_limit,
            },
        )
        self.llm.set_request_observer(self._on_llm_event)
        print(f"[config] experiment_name={self.experiment_name}")
        print(f"[config] model_name={self.llm.model_name}, base_url={self.llm.base_url}")
        print(f"[config] scoring_mode={self.judge.scoring_mode}")
        print(f"[config] train_label_mode={self.train_label_mode}")
        print(f"[config] train_limit={self.train_limit}, test_limit={self.test_limit}")
    
    def load_problems(self, path: str):
        """Load problem dataset"""
        with open(path, 'r') as f:
            return json.load(f)
    
    def run_baseline_without_memory(self, problems: list, limit: int = 50):
        """Run baseline WITHOUT memory and WITHOUT building new memories"""
        print("\n=== BASELINE: Solving without memory ===\n")
        print(f"Using random seed: {self.random_seed} for deterministic seeding")
        total = min(limit, len(problems))
        
        for idx, problem in enumerate(tqdm(problems[:limit], desc="Baseline"), start=1):
            solution = self.llm.solve_math_problem(
                problem['question'],
                trace_context={
                    "stage": "baseline",
                    "problem_id": problem['id'],
                    "mode": "no_memory",
                    "step": idx,
                },
            )
            
            evaluation = self.judge.evaluate_with_reasoning(
                problem['question'],
                solution['answer'],
                problem['expected_value']
            )
            
            result = {
                'problem_id': problem['id'],
                'question': problem['question'],
                'solution': solution,
                'evaluation': evaluation
            }
            
            self.results['baseline'].append(result)
            self.wandb_logger.log_step_metric(
                stage="baseline",
                step=idx,
                metrics={
                    "success": int(evaluation['success']),
                    "response_length_chars": len(solution.get('full_response', '')),
                    "response_length_words": len(solution.get('full_response', '').split()),
                    "response_truncated": int(solution.get('response_truncated', False)),
                    "finish_reason": solution.get('finish_reason'),
                    "used_max_tokens": solution.get('used_max_tokens'),
                },
            )
            if self._should_checkpoint(idx):
                self.save_checkpoint(stage='baseline', processed=idx, total=total)
        
        accuracy = sum(1 for r in self.results['baseline'] if r['evaluation']['success']) / len(self.results['baseline'])
        print(f"\nBaseline Accuracy: {accuracy:.2%}")
    
    def run_with_memory(self, problems: list, limit: int = 50):
        """Run with memory retrieval"""
        print("\n=== WITH MEMORY: Solving with retrieval ===\n")
        
        if len(self.memory_bank) == 0:
            print("Warning: Memory bank is empty!")
            return
        
        total = min(limit, len(problems))

        for idx, problem in enumerate(tqdm(problems[:limit], desc="With Memory"), start=1):
            # Retrieve with answer leak protection
            retrieved = self.retriever.retrieve(
                problem['question'],
                self.memory_bank.get_all_memories(),
                top_k=2,
                expected_value=problem['expected_value']
            )
            
            # Format memories for prompt
            memory_context = self.retriever.format_memories_for_prompt(retrieved)
            
            # Solve with memory
            solution = self.llm.solve_math_problem(
                problem['question'],
                retrieved_memories=memory_context,
                trace_context={
                    "stage": "with_memory",
                    "problem_id": problem['id'],
                    "mode": "with_memory",
                    "step": idx,
                    "num_memories_retrieved": len(retrieved),
                    "retrieved_memory_titles": [m.title for m, _ in retrieved],
                },
            )
            
            evaluation = self.judge.evaluate_with_reasoning(
                problem['question'],
                solution['answer'],
                problem['expected_value']
            )
            
            result = {
                'problem_id': problem['id'],
                'question': problem['question'],
                'retrieved_memories': [m.title for m, _ in retrieved],
                'num_memories_retrieved': len(retrieved),
                'solution': solution,
                'evaluation': evaluation
            }
            
            self.results['with_memory'].append(result)
            self.wandb_logger.log_step_metric(
                stage="with_memory",
                step=idx,
                metrics={
                    "success": int(evaluation['success']),
                    "response_length_chars": len(solution.get('full_response', '')),
                    "response_length_words": len(solution.get('full_response', '').split()),
                    "response_truncated": int(solution.get('response_truncated', False)),
                    "finish_reason": solution.get('finish_reason'),
                    "used_max_tokens": solution.get('used_max_tokens'),
                    "num_memories_retrieved": len(retrieved),
                },
            )
            if self._should_checkpoint(idx):
                self.save_checkpoint(stage='with_memory', processed=idx, total=total)
        
        accuracy = sum(1 for r in self.results['with_memory'] if r['evaluation']['success']) / len(self.results['with_memory'])
        print(f"\nWith Memory Accuracy: {accuracy:.2%}")
        print(f"Memory bank size: {len(self.memory_bank)} items")
    
    def save_results(self):
        """Save all results with statistical analysis"""
        results_path = self.results_dir / 'phase1_results.json'
        with results_path.open('w') as f:
            json.dump(self.results, f, indent=2)

        summary = self._build_summary()
        summary_path = self.results_dir / 'phase1_summary.json'
        with summary_path.open('w') as f:
            json.dump(summary, f, indent=2)
        self.wandb_logger.log_summary(summary)
        
        # Print results
        print("\n" + "="*70)
        print("PHASE 1 RESULTS")
        print("="*70)
        print(
            f"Baseline Accuracy:    {summary['baseline_accuracy']:.2%} "
            f"(95% CI: [{summary['baseline_ci_lower']:.2%}, {summary['baseline_ci_upper']:.2%}])"
        )
        print(
            f"With Memory Accuracy: {summary['with_memory_accuracy']:.2%} "
            f"(95% CI: [{summary['with_memory_ci_lower']:.2%}, {summary['with_memory_ci_upper']:.2%}])"
        )
        print(f"Absolute Improvement: {summary['absolute_improvement']:+.2%}")
        print(f"Relative Improvement: {summary['relative_improvement']:+.2%}")
        print(f"Memory Bank Size:     {len(self.memory_bank)} items")
        print(
            f"Baseline Truncated:   {summary['baseline_truncated_count']}/{len(self.results['baseline'])} "
            f"({summary['baseline_truncated_rate']:.2%})"
        )
        print(
            f"With Memory Truncated:{summary['with_memory_truncated_count']}/{len(self.results['with_memory'])} "
            f"({summary['with_memory_truncated_rate']:.2%})"
        )
        print(
            f"Baseline Incomplete+Wrong:    {summary['baseline_incomplete_or_error_and_incorrect_count']}"
        )
        print(
            f"With Memory Incomplete+Wrong: {summary['with_memory_incomplete_or_error_and_incorrect_count']}"
        )
        if summary.get('mcnemar_discordant_total', 0) > 0:
            print(
                f"McNemar (paired) p-value: {summary['mcnemar_p_value']:.6f} "
                f"(improved={summary['mcnemar_improved_count']}, "
                f"regressed={summary['mcnemar_regressed_count']})"
            )
            if summary.get('mcnemar_significant', False):
                print("✓ Paired improvement is statistically significant at p < 0.05")
            else:
                print("⚠ Paired improvement is not statistically significant at p < 0.05")
        else:
            print("McNemar (paired) p-value: n/a (no discordant pairs)")
        print()
        if summary['statistically_significant']:
            print("✓ Improvement is statistically significant at 95% confidence")
            print("  (Memory CI lower bound > Baseline CI upper bound)")
        else:
            print("⚠ Improvement not statistically significant at 95% confidence")
            print("  (Confidence intervals overlap)")
        print("="*70)

    def save_checkpoint(self, stage: str, processed: int, total: int):
        """Persist intermediate experiment state during long runs."""
        checkpoint_results_path = self.results_dir / 'phase1_results_checkpoint.json'
        with checkpoint_results_path.open('w') as f:
            json.dump(self.results, f, indent=2)

        checkpoint_summary = self._build_summary()
        checkpoint_summary['checkpoint_stage'] = stage
        checkpoint_summary['checkpoint_processed'] = processed
        checkpoint_summary['checkpoint_total'] = total
        checkpoint_summary['checkpoint_every'] = self.checkpoint_every
        checkpoint_summary['checkpoint_kind'] = 'evaluation'
        checkpoint_summary_path = self.results_dir / 'phase1_summary_checkpoint.json'
        with checkpoint_summary_path.open('w') as f:
            json.dump(checkpoint_summary, f, indent=2)

        print(f"[checkpoint] {stage}: saved {processed}/{total}")

    def save_training_checkpoint(self, processed: int, total: int):
        """Persist memory-bank progress while building from training set."""
        checkpoint = {
            'checkpoint_kind': 'training',
            'checkpoint_processed': processed,
            'checkpoint_total': total,
            'checkpoint_every': self.checkpoint_every,
            'memory_bank_size': len(self.memory_bank),
            'random_seed': self.random_seed
        }
        checkpoint_path = self.results_dir / 'phase1_training_checkpoint.json'
        with checkpoint_path.open('w') as f:
            json.dump(checkpoint, f, indent=2)

    def _build_summary(self) -> dict:
        """Build summary metrics from currently accumulated results."""
        baseline_n = len(self.results['baseline'])
        with_memory_n = len(self.results['with_memory'])
        baseline_successes = sum(1 for r in self.results['baseline'] if r['evaluation']['success'])
        memory_successes = sum(1 for r in self.results['with_memory'] if r['evaluation']['success'])

        baseline_acc = baseline_successes / baseline_n if baseline_n else 0
        memory_acc = memory_successes / with_memory_n if with_memory_n else 0
        baseline_ci = self._compute_wilson_ci(baseline_successes, baseline_n)
        memory_ci = self._compute_wilson_ci(memory_successes, with_memory_n)
        baseline_completion = self._completion_stats(self.results['baseline'])
        memory_completion = self._completion_stats(self.results['with_memory'])
        paired_stats = self._mcnemar_stats()

        return {
            'baseline_accuracy': baseline_acc,
            'baseline_ci_lower': baseline_ci[0],
            'baseline_ci_upper': baseline_ci[1],
            'with_memory_accuracy': memory_acc,
            'with_memory_ci_lower': memory_ci[0],
            'with_memory_ci_upper': memory_ci[1],
            'absolute_improvement': memory_acc - baseline_acc,
            'relative_improvement': (memory_acc - baseline_acc) / baseline_acc if baseline_acc > 0 else 0,
            'confidence_intervals_overlap': not (memory_ci[0] > baseline_ci[1]),
            'statistically_significant': memory_ci[0] > baseline_ci[1],
            'memory_bank_size': len(self.memory_bank),
            'problems_tested': baseline_n,
            'with_memory_problems_tested': with_memory_n,
            'random_seed': self.random_seed,
            'baseline_truncated_count': baseline_completion['truncated_count'],
            'baseline_truncated_rate': baseline_completion['truncated_rate'],
            'baseline_incomplete_or_error_count': baseline_completion['incomplete_or_error_count'],
            'baseline_incomplete_or_error_rate': baseline_completion['incomplete_or_error_rate'],
            'baseline_incomplete_or_error_and_incorrect_count': baseline_completion['incomplete_or_error_and_incorrect_count'],
            'with_memory_truncated_count': memory_completion['truncated_count'],
            'with_memory_truncated_rate': memory_completion['truncated_rate'],
            'with_memory_incomplete_or_error_count': memory_completion['incomplete_or_error_count'],
            'with_memory_incomplete_or_error_rate': memory_completion['incomplete_or_error_rate'],
            'with_memory_incomplete_or_error_and_incorrect_count': memory_completion['incomplete_or_error_and_incorrect_count'],
            'mcnemar_improved_count': paired_stats['improved_count'],
            'mcnemar_regressed_count': paired_stats['regressed_count'],
            'mcnemar_both_correct_count': paired_stats['both_correct_count'],
            'mcnemar_both_incorrect_count': paired_stats['both_incorrect_count'],
            'mcnemar_discordant_total': paired_stats['discordant_total'],
            'mcnemar_p_value': paired_stats['p_value'],
            'mcnemar_significant': paired_stats['significant'],
            'mcnemar_pairs_used': paired_stats['pairs_used'],
        }

    def _should_checkpoint(self, processed: int) -> bool:
        if self.checkpoint_every <= 0:
            return False
        return processed % self.checkpoint_every == 0

    def _resolve_limit(self, requested: int, available: int) -> int:
        """Resolve configured limit against available rows; <=0 means use all."""
        if requested <= 0:
            return available
        return min(requested, available)

    @staticmethod
    def _slugify(value: str) -> str:
        import re
        slug = re.sub(r'[^a-zA-Z0-9]+', '_', value.strip().lower()).strip('_')
        return slug or 'model'

    @staticmethod
    def _resolve_train_label_mode(raw_mode: str) -> str:
        mode = (raw_mode or 'verified').strip().lower()
        valid_modes = {'verified', 'self_reflect_strict', 'self_reflect_with_fallback'}
        if mode not in valid_modes:
            print(
                f"[config] invalid RBSLM_TRAIN_LABEL_MODE={raw_mode!r}; "
                "falling back to 'verified'"
            )
            return 'verified'
        return mode

    def _on_llm_event(self, event: dict):
        stage = str(event.get("stage", "unknown"))
        call_type = str(event.get("call_type", "unknown"))
        self.wandb_logger.log_llm_event(stage=stage, call_type=call_type, event=event)

    def close(self):
        self.wandb_logger.finish()
    
    def _compute_wilson_ci(self, successes: int, n: int, confidence: float = 0.95) -> tuple:
        """Compute Wilson score confidence interval for binomial proportion"""
        if n == 0:
            return (0.0, 0.0)
        
        import math
        
        p = successes / n
        z = 1.96  # 95% confidence
        
        denominator = 1 + z**2 / n
        center = (p + z**2 / (2*n)) / denominator
        margin = z * math.sqrt(p * (1-p) / n + z**2 / (4*n**2)) / denominator
        
        return (max(0, center - margin), min(1, center + margin))

    def _mcnemar_stats(self) -> dict:
        """
        Compute exact two-sided McNemar p-value from paired baseline/with-memory outcomes.
        Uses problem_id intersection to align paired samples.
        """
        import math

        baseline_by_id = {
            record.get('problem_id'): bool(record.get('evaluation', {}).get('success', False))
            for record in self.results['baseline']
            if record.get('problem_id') is not None
        }
        memory_by_id = {
            record.get('problem_id'): bool(record.get('evaluation', {}).get('success', False))
            for record in self.results['with_memory']
            if record.get('problem_id') is not None
        }

        shared_ids = sorted(set(baseline_by_id.keys()) & set(memory_by_id.keys()))
        improved = 0  # baseline wrong, with-memory correct
        regressed = 0  # baseline correct, with-memory wrong
        both_correct = 0
        both_incorrect = 0

        for problem_id in shared_ids:
            b = baseline_by_id[problem_id]
            m = memory_by_id[problem_id]
            if (not b) and m:
                improved += 1
            elif b and (not m):
                regressed += 1
            elif b and m:
                both_correct += 1
            else:
                both_incorrect += 1

        discordant = improved + regressed
        if discordant == 0:
            p_value = 1.0
        else:
            k = max(improved, regressed)
            tail = sum(math.comb(discordant, i) * (0.5 ** discordant) for i in range(k, discordant + 1))
            p_value = min(1.0, 2.0 * tail)

        return {
            'improved_count': improved,
            'regressed_count': regressed,
            'both_correct_count': both_correct,
            'both_incorrect_count': both_incorrect,
            'discordant_total': discordant,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'pairs_used': len(shared_ids),
        }

    def _completion_stats(self, records: list) -> dict:
        """Compute completion/truncation stats from recorded solution metadata."""
        n = len(records)
        if n == 0:
            return {
                'truncated_count': 0,
                'truncated_rate': 0.0,
                'incomplete_or_error_count': 0,
                'incomplete_or_error_rate': 0.0,
                'incomplete_or_error_and_incorrect_count': 0
            }

        truncated_count = 0
        incomplete_or_error_count = 0
        incomplete_or_error_and_incorrect_count = 0

        for record in records:
            solution = record.get('solution', {})
            finish_reason = solution.get('finish_reason')
            truncated = solution.get('response_truncated', False) or finish_reason == 'length'
            incomplete_or_error = truncated or finish_reason == 'error'
            correct = bool(record.get('evaluation', {}).get('success', False))

            if truncated:
                truncated_count += 1
            if incomplete_or_error:
                incomplete_or_error_count += 1
                if not correct:
                    incomplete_or_error_and_incorrect_count += 1

        return {
            'truncated_count': truncated_count,
            'truncated_rate': truncated_count / n,
            'incomplete_or_error_count': incomplete_or_error_count,
            'incomplete_or_error_rate': incomplete_or_error_count / n,
            'incomplete_or_error_and_incorrect_count': incomplete_or_error_and_incorrect_count
        }

def main():
    experiment = Phase1Experiment()
    try:
        train_problems = experiment.load_problems('data/train_problems.json')
        test_problems = experiment.load_problems('data/test_problems.json')
        train_limit = experiment._resolve_limit(experiment.train_limit, len(train_problems))
        test_limit = experiment._resolve_limit(experiment.test_limit, len(test_problems))
        print(
            f"[config] using train_limit={train_limit}/{len(train_problems)} "
            f"test_limit={test_limit}/{len(test_problems)}"
        )
        
        # Build memory bank ONCE from training set
        print("Building memory bank from training set...")
        for idx, problem in enumerate(tqdm(train_problems[:train_limit], desc="Training"), start=1):
            solution = experiment.llm.solve_math_problem(
                problem['question'],
                trace_context={
                    "stage": "training",
                    "problem_id": problem['id'],
                    "mode": "memory_build",
                    "step": idx,
                },
            )
            evaluation = experiment.judge.evaluate_with_reasoning(
                problem['question'], 
                solution['answer'], 
                problem['expected_value']
            )
            verified_success = bool(evaluation['success'])
            memory_label_success = verified_success
            self_reflect_attempted = 0
            self_reflect_success = -1
            self_reflect_parse_failed = 0
            self_reflect_parse_failure_reason = ""
            self_reflect_used_fallback = 0
            self_reflect_confidence = -1
            memory_extraction_skipped = 0
            skip_reason = ""

            if experiment.train_label_mode != 'verified':
                self_reflect_attempted = 1
                self_reflect = experiment.llm.self_reflect_trajectory_success(
                    problem['question'],
                    solution.get('full_response', ''),
                    trace_context={
                        "stage": "training",
                        "problem_id": problem['id'],
                        "mode": "memory_build",
                        "step": idx,
                    },
                )
                self_reflect_success = int(bool(self_reflect.get('success', False)))
                self_reflect_parse_failed = int(bool(self_reflect.get('parse_failed', False)))
                self_reflect_parse_failure_reason = str(self_reflect.get('parse_failure_reason', '') or '')
                confidence = self_reflect.get('confidence')
                self_reflect_confidence = int(confidence) if isinstance(confidence, int) else -1

                if self_reflect_parse_failed:
                    if experiment.train_label_mode == 'self_reflect_strict':
                        memory_extraction_skipped = 1
                        skip_reason = 'self_reflect_parse_failed_strict'
                    else:
                        self_reflect_used_fallback = 1
                        memory_label_success = verified_success
                else:
                    memory_label_success = bool(self_reflect.get('success', False))

            memories = []
            if not memory_extraction_skipped:
                memories = experiment.extractor.extract_from_trajectory(
                    problem['id'],
                    problem['question'],
                    {**solution, 'expected': problem['expected_value']},
                    memory_label_success,
                    trace_context={
                        "stage": "training",
                        "problem_id": problem['id'],
                        "mode": "memory_build",
                        "step": idx,
                        "train_label_mode": experiment.train_label_mode,
                        "verified_success": verified_success,
                        "memory_label_success": memory_label_success,
                        "self_reflect_attempted": bool(self_reflect_attempted),
                        "self_reflect_parse_failed": bool(self_reflect_parse_failed),
                        "self_reflect_used_fallback": bool(self_reflect_used_fallback),
                    },
                )
                experiment.memory_bank.add_memories(memories)

            experiment.wandb_logger.log_step_metric(
                stage="training",
                step=idx,
                metrics={
                    "train_label_mode": experiment.train_label_mode,
                    "verified_success": int(verified_success),
                    "self_reflect_attempted": int(self_reflect_attempted),
                    "self_reflect_success": int(self_reflect_success),
                    "self_reflect_parse_failed": int(self_reflect_parse_failed),
                    "self_reflect_parse_failure_reason": self_reflect_parse_failure_reason,
                    "self_reflect_used_fallback": int(self_reflect_used_fallback),
                    "self_reflect_confidence": int(self_reflect_confidence),
                    "memory_label_success": int(memory_label_success),
                    "trajectory_success": int(memory_label_success),
                    "memory_extraction_skipped": int(memory_extraction_skipped),
                    "skip_reason": skip_reason,
                    "num_memories_extracted": len(memories) if not memory_extraction_skipped else 0,
                    "memory_bank_size": len(experiment.memory_bank),
                    "solve_response_length_chars": len(solution.get('full_response', '')),
                    "solve_response_length_words": len(solution.get('full_response', '').split()),
                    "solve_response_truncated": int(solution.get('response_truncated', False)),
                    "solve_finish_reason": solution.get('finish_reason'),
                    "extract_response_length_chars": (
                        experiment.extractor.last_response_length_chars if not memory_extraction_skipped else 0
                    ),
                    "extract_response_length_words": (
                        experiment.extractor.last_response_length_words if not memory_extraction_skipped else 0
                    ),
                    "extract_finish_reason": (
                        experiment.extractor.last_finish_reason if not memory_extraction_skipped else "skipped"
                    ),
                },
            )
            if experiment._should_checkpoint(idx):
                experiment.save_training_checkpoint(processed=idx, total=train_limit)
        
        print(f"Memory bank built: {len(experiment.memory_bank)} items\n")
        
        # Test 1: Baseline WITHOUT memory (no retrieval, no building)
        print("=== Test 1: Baseline WITHOUT memory ===")
        experiment.run_baseline_without_memory(test_problems, limit=test_limit)
        
        # Test 2: WITH memory (with retrieval)
        print("\n=== Test 2: WITH memory ===")
        experiment.run_with_memory(test_problems, limit=test_limit)
        
        experiment.save_results()
    finally:
        experiment.close()

if __name__ == '__main__':
    main()
