#!/usr/bin/env python3
"""Run evaluator checks on sampled LLM events.

Usage:
  PYTHONPATH=src python test_evaluator.py
  PYTHONPATH=src python test_evaluator.py --input results/wandb_logs/test_llm_events.json --mode flexible
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from judge.evaluator import MathJudge


def _case_expected(case: Dict, mode: str):
    key = f"expected_success_{mode}"
    return case.get(key)


def run_cases(cases: List[Dict], mode: str):
    judge = MathJudge(None, scoring_mode=mode)
    pass_count = 0
    mismatch_count = 0

    print(f"\n=== Evaluator Mode: {mode} ===")
    for idx, case in enumerate(cases, start=1):
        raw_answer = case.get("raw_answer", "")
        ground_truth = case.get("ground_truth", "")
        result = judge.evaluate_with_reasoning(
            question=case.get("question", ""),
            solution=raw_answer,
            expected_answer=ground_truth,
        )

        expected = _case_expected(case, mode)
        case_pass = True if expected is None else (result["success"] == expected)
        if case_pass:
            pass_count += 1
        else:
            mismatch_count += 1

        print(f"\n[{idx:02d}] {case.get('id')}")
        print(f"  stage/problem: {case.get('stage')} / {case.get('problem_id')}")
        print(f"  finish_reason: {case.get('finish_reason')} | truncated={case.get('response_truncated')}")
        print(f"  raw_answer: {raw_answer}")
        print(f"  ground_truth: {ground_truth}")
        print(f"  parsed_predicted_number: {result.get('predicted_number')}")
        print(f"  parsed_expected_number: {result.get('expected_number')}")
        print(f"  normalized_predicted: {result.get('predicted_normalized')}")
        print(f"  normalized_expected: {result.get('expected_normalized')}")
        print(f"  evaluator_success: {result.get('success')}")
        if expected is not None:
            print(f"  expected_success_{mode}: {expected}")
            print(f"  case_pass: {case_pass}")
        legacy = case.get("legacy_success")
        if legacy is not None:
            print(f"  legacy_success_from_phase1_results: {legacy}")

    total = len(cases)
    print("\n--- Summary ---")
    print(f"mode: {mode}")
    print(f"total_cases: {total}")
    print(f"passed: {pass_count}")
    print(f"mismatches: {mismatch_count}")
    print(f"pass_rate: {pass_count / total:.2%}" if total else "pass_rate: n/a")
    return mismatch_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/wandb_logs/test_llm_events.json",
        help="Path to sampled evaluator cases JSON",
    )
    parser.add_argument(
        "--mode",
        choices=["flexible", "strict", "both"],
        default="both",
        help="Scoring mode to evaluate",
    )
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit non-zero when expected_success mismatches are found",
    )
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Input JSON not found: {path}")

    payload = json.loads(path.read_text())
    cases = payload.get("cases", [])
    if not cases:
        raise ValueError(f"No cases found in: {path}")

    print(f"Loaded {len(cases)} cases from {path}")

    total_mismatches = 0
    if args.mode in {"flexible", "both"}:
        total_mismatches += run_cases(cases, mode="flexible")
    if args.mode in {"strict", "both"}:
        total_mismatches += run_cases(cases, mode="strict")

    if args.fail_on_mismatch and total_mismatches > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
