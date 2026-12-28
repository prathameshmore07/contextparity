"""Reproducible benchmark & ablation script for ContextParity.

Runs:
1. Cross-language token-length & non-additivity audit across EN / HI / MR.
2. Truncation-strategy ablation (right, left, middle_out, head_tail) across budgets.
3. Matching-strategy ablation (shared_prefix exact vs binary search, exact_subset,
   greedy_weighted) measuring retention, runtime, verification calls, and infeasibility.
4. Controlled synthetic oracle ablation comparing full_context,
   conventional_truncation, and matched_context (explicitly NOT a real LLM result).

Usage:
    python scripts/run_benchmark.py --tokenizer utf8_bytes
    python scripts/run_benchmark.py --tokenizer hf:Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from contextparity.dataset import load_dataset  # noqa: E402
from contextparity.discrepancy import (  # noqa: E402
    detect_truncation_discrepancy,
    summarize_discrepancies,
)
from contextparity.evaluation import run_budget_audit, run_model_experiment  # noqa: E402
from contextparity.inference import EvidencePresenceOracle  # noqa: E402
from contextparity.matching import match_context  # noqa: E402
from contextparity.schemas import MatchingStrategy, TruncationStrategy  # noqa: E402
from contextparity.stats import contains_answer_score  # noqa: E402
from contextparity.tokenization import (  # noqa: E402
    build_prompt,
    load_tokenizer,
    measure_non_additivity,
)
from contextparity.truncation import simulate_example_truncation  # noqa: E402
from contextparity.utils import write_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible ContextParity ablations.")
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "examples" / "aligned_en_hi_mr.jsonl"),
    )
    parser.add_argument("--tokenizer", default="utf8_bytes")
    parser.add_argument("--budgets", default="600,800,1000,1200,1600,2200")
    parser.add_argument("--output", default=str(ROOT / "results" / "benchmark_summary.json"))
    args = parser.parse_args()

    examples = load_dataset(args.dataset)
    tokenizer = load_tokenizer(args.tokenizer)
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    languages = ["en", "hi", "mr"]

    # 1. Token expansion & non-additivity statistics relative to English.
    length_rows: list[dict[str, Any]] = []
    additivity_rows: list[dict[str, Any]] = []
    for ex in examples:
        counts: dict[str, int] = {}
        for lang in languages:
            fp = build_prompt(ex.languages[lang], tokenizer)
            counts[lang] = fp.token_count
            audit = measure_non_additivity(ex.example_id, ex.languages[lang], tokenizer)
            additivity_rows.append(audit.model_dump())
        en_c = max(1, counts["en"])
        length_rows.append(
            {
                "example_id": ex.example_id,
                "tokens": counts,
                "ratio_vs_en": {lang: round(counts[lang] / en_c, 3) for lang in languages},
            }
        )

    # 2. Truncation strategy ablation across budgets.
    trunc_strategies: tuple[TruncationStrategy, ...] = ("right", "left", "middle_out", "head_tail")
    trunc_ablation: list[dict[str, Any]] = []
    for b in budgets:
        for strat in trunc_strategies:
            reports = [
                detect_truncation_discrepancy(
                    ex,
                    simulate_example_truncation(
                        ex, tokenizer, b, strategy=strat, languages=languages
                    ),
                )
                for ex in examples
            ]
            s = summarize_discrepancies(reports)
            trunc_ablation.append({"budget": b, "strategy": strat, **s})

    # 3. Matching strategy ablation across budgets.
    match_strategies: tuple[MatchingStrategy, ...] = (
        "shared_prefix",
        "exact_subset",
        "greedy_weighted",
    )
    match_ablation: list[dict[str, Any]] = []
    for b in budgets:
        for strat in match_strategies:
            results = [
                match_context(
                    ex,
                    tokenizer,
                    b,
                    strategy=strat,
                    languages=languages,
                    include_rendered_prompts=False,
                )
                for ex in examples
            ]
            feasible = [r for r in results if r.feasible]
            match_ablation.append(
                {
                    "budget": b,
                    "strategy": strat,
                    "feasible_count": len(feasible),
                    "infeasible_count": len(results) - len(feasible),
                    "mean_retention_feasible": (
                        sum(r.information_retention_ratio for r in feasible) / len(feasible)
                        if feasible
                        else 0.0
                    ),
                    "total_verification_calls": sum(r.verification_calls for r in results),
                    "total_runtime_ms": round(sum(r.runtime_ms for r in results), 3),
                    "feasible_budget_violations": sum(len(r.budget_violations) for r in feasible),
                    "all_order_preserved": all(r.order_preserved for r in results),
                }
            )

    # 4. Controlled end-to-end oracle ablation (SYNTHETIC verification, NOT LLM performance).
    oracle = EvidencePresenceOracle(
        {
            "Condensation occurs": "condensation",
            "संघनन तब होता": "संघनन",
            "संघनन तेव्हा होते": "संघनन",
            "standard borrowing period for printed books is 14 days": "14 days",
            "उधार लेने की सामान्य अवधि 14 दिन": "14 दिन",
            "घेण्याचा सामान्य कालावधी 14 दिवस": "14 दिवस",
            "Platform 7": "Platform 7",
            "प्लेटफ़ॉर्म 7": "प्लेटफ़ॉर्म 7",
            "प्लॅटफॉर्म 7": "प्लॅटफॉर्म 7",
            "Wednesday mornings": "Wednesday",
            "बुधवार की सुबह": "बुधवार",
            "बुधवारी सकाळी": "बुधवार",
        }
    )
    oracle_runs: list[dict[str, Any]] = []
    for b in budgets:
        exp = run_model_experiment(
            examples,
            tokenizer,
            oracle,
            budget=b,
            languages=languages,
            truncation_strategy="right",
            matching_strategy="shared_prefix",
            scorer=contains_answer_score,
            reference_language="en",
            seed=42,
        )
        oracle_runs.append(
            {
                "budget": b,
                "note": "SYNTHETIC EvidencePresenceOracle (software verification only, NOT LLM).",
                "by_condition": exp["statistics"]["by_condition"],
                "language_gaps": exp["statistics"]["language_gaps"],
                "paired_tests": exp["statistics"]["paired_tests"],
            }
        )

    # Also run one full budget audit snapshot at the median budget.
    mid_budget = budgets[len(budgets) // 2]
    sample_audit = run_budget_audit(
        examples,
        tokenizer,
        budget=mid_budget,
        languages=languages,
        truncation_strategy="right",
        matching_strategy="shared_prefix",
        seed=42,
    )

    payload = {
        "tokenizer": tokenizer.name,
        "is_exact_model_tokenizer": tokenizer.is_exact_model_tokenizer,
        "num_examples": len(examples),
        "languages": languages,
        "token_length_audit": length_rows,
        "additivity_non_zero_count": sum(1 for a in additivity_rows if not a["is_additive"]),
        "truncation_ablation": trunc_ablation,
        "matching_ablation": match_ablation,
        "synthetic_oracle_ablation": oracle_runs,
        "sample_audit_config_sha256": sample_audit["config_sha256"],
        "sample_audit_dataset_sha256": sample_audit["dataset_sha256"],
    }
    out_path = write_json(args.output, payload)
    print(json.dumps({"written_to": str(out_path), "tokenizer": tokenizer.name}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
