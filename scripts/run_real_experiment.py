"""Run REAL open-weight tokenizer audits, algorithm scaling benchmarks, and pilot LLM eval.

Usage:
    python scripts/run_real_experiment.py \
      --dataset data/benchmarks/belebele_multidoc_en_hi_mr.jsonl \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --audit-only

    python scripts/run_real_experiment.py \
      --dataset data/benchmarks/belebele_multidoc_en_hi_mr.jsonl \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --n-eval 30 \
      --budgets 550,750,950
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from contextparity.dataset import load_dataset  # noqa: E402
from contextparity.evaluation import run_budget_audit, run_model_experiment  # noqa: E402
from contextparity.inference import HuggingFaceCausalLMRunner  # noqa: E402
from contextparity.matching import match_context  # noqa: E402
from contextparity.schemas import MatchingStrategy, RenderConfig  # noqa: E402
from contextparity.tokenization import (  # noqa: E402
    HuggingFaceTokenizerAdapter,
    build_prompt,
    measure_non_additivity,
)
from contextparity.utils import write_json  # noqa: E402

_CHOICE_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def extract_mcq_choice(text: str) -> str:
    """Strictly parse a leading or standalone A/B/C/D answer letter."""
    cleaned = text.strip()
    if not cleaned:
        return "INVALID"
    first_char = cleaned[0].upper()
    if first_char in ("A", "B", "C", "D") and (
        len(cleaned) == 1 or cleaned[1] in (" ", ".", ":", ")", "\n", ",", "।")
    ):
        return first_char
    m = _CHOICE_RE.search(cleaned)
    return m.group(1).upper() if m else "INVALID"


def mcq_exact_scorer(prediction: str, reference: str | None) -> bool | None:
    if reference is None:
        return None
    return extract_mcq_choice(prediction) == reference.strip().upper()


def _summarize_tokenizer_lengths(
    examples: list[Any], tokenizer: HuggingFaceTokenizerAdapter, cfg: RenderConfig
) -> dict[str, Any]:
    langs = ["en", "hi", "mr"]
    per_lang: dict[str, list[int]] = {lang: [] for lang in langs}
    ratios: dict[str, list[float]] = {"hi": [], "mr": []}
    non_additive = 0
    deltas: list[int] = []
    ambiguous_spans = 0
    system_folded = 0
    bos_check_ok = 0

    for ex in examples:
        counts: dict[str, int] = {}
        for lang in langs:
            fp = build_prompt(ex.languages[lang], tokenizer, render_config=cfg)
            counts[lang] = fp.token_count
            per_lang[lang].append(fp.token_count)
            if not fp.spans_unambiguous:
                ambiguous_spans += 1
            if fp.system_role_folded:
                system_folded += 1
            if fp.canonical_chat_template_ids:
                bos_check_ok += 1
            add = measure_non_additivity(
                ex.example_id, ex.languages[lang], tokenizer, render_config=cfg
            )
            deltas.append(add.additivity_delta)
            if not add.is_additive:
                non_additive += 1
        en_c = max(1, counts["en"])
        ratios["hi"].append(counts["hi"] / en_c)
        ratios["mr"].append(counts["mr"] / en_c)

    return {
        "tokenizer_name": tokenizer.name,
        "tokenizer_revision": tokenizer.revision,
        "is_fast": bool(getattr(tokenizer.raw_tokenizer, "is_fast", False)),
        "has_chat_template": tokenizer.supports_chat_template,
        "bos_token": tokenizer.raw_tokenizer.bos_token,
        "eos_token": tokenizer.raw_tokenizer.eos_token,
        "pad_token": tokenizer.raw_tokenizer.pad_token,
        "n_examples": len(examples),
        "canonical_template_id_prompts": bos_check_ok,
        "system_role_folded_prompts": system_folded,
        "ambiguous_span_prompts": ambiguous_spans,
        "non_additive_prompts": non_additive,
        "total_prompts": len(deltas),
        "additivity_delta_range": [min(deltas), max(deltas)],
        "mean_additivity_delta": float(np.mean(deltas)),
        "token_stats_by_language": {
            lang: {
                "mean": float(np.mean(per_lang[lang])),
                "median": float(np.median(per_lang[lang])),
                "p25": float(np.quantile(per_lang[lang], 0.25)),
                "p75": float(np.quantile(per_lang[lang], 0.75)),
                "min": int(min(per_lang[lang])),
                "max": int(max(per_lang[lang])),
            }
            for lang in langs
        },
        "expansion_ratio_vs_en": {
            lang: {
                "mean": float(np.mean(ratios[lang])),
                "median": float(np.median(ratios[lang])),
                "min": float(min(ratios[lang])),
                "max": float(max(ratios[lang])),
            }
            for lang in ("hi", "mr")
        },
    }


def _run_algorithm_scaling(
    examples: list[Any], tokenizer: HuggingFaceTokenizerAdapter, budget: int, cfg: RenderConfig
) -> list[dict[str, Any]]:
    subset = examples[: min(10, len(examples))]
    strategies: tuple[MatchingStrategy, ...] = (
        "shared_prefix",
        "exact_subset",
        "exhaustive",
        "greedy_weighted",
    )
    rows: list[dict[str, Any]] = []
    for strat in strategies:
        results = [
            match_context(
                ex,
                tokenizer,
                budget,
                strategy=strat,
                languages=["en", "hi", "mr"],
                render_config=cfg,
                include_rendered_prompts=False,
            )
            for ex in subset
        ]
        feasible = [r for r in results if r.feasible]
        status_counts: dict[str, int] = {}
        for r in results:
            status_counts[r.optimality_status] = status_counts.get(r.optimality_status, 0) + 1
        rows.append(
            {
                "strategy": strat,
                "budget": budget,
                "n_examples": len(subset),
                "feasible_count": len(feasible),
                "infeasible_count": len(results) - len(feasible),
                "mean_retention_feasible": (
                    float(np.mean([r.information_retention_ratio for r in feasible]))
                    if feasible
                    else None
                ),
                "mean_runtime_ms": float(np.mean([r.runtime_ms for r in results])),
                "total_verification_calls": sum(r.verification_calls for r in results),
                "total_nodes_visited": sum(r.nodes_visited for r in results),
                "feasible_budget_violations": sum(len(r.budget_violations) for r in feasible),
                "optimality_status_counts": status_counts,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real HF tokenizer & LLM experiments.")
    parser.add_argument(
        "--dataset",
        default="data/benchmarks/belebele_multidoc_en_hi_mr.jsonl",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-eval", type=int, default=30)
    parser.add_argument("--budgets", default="", help="Comma-separated budgets; auto if empty.")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output-dir", default="results/real_qwen25_05b")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = load_dataset(args.dataset)
    cfg = RenderConfig(use_chat_template=True, add_generation_prompt=True)

    tokenizer = HuggingFaceTokenizerAdapter(args.model, revision=args.revision)
    tok_stats = _summarize_tokenizer_lengths(examples, tokenizer, cfg)

    if args.budgets.strip():
        budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    else:
        # Pick budgets spanning EN median -> HI/MR median -> HI/MR p75 (purely from token lengths).
        en_med = int(round(tok_stats["token_stats_by_language"]["en"]["median"]))
        hi_med = int(round(tok_stats["token_stats_by_language"]["hi"]["median"]))
        mr_p75 = int(round(tok_stats["token_stats_by_language"]["mr"]["p75"]))
        budgets = sorted({en_med, int((en_med + hi_med) // 2), hi_med, mr_p75})

    audits_summary: list[dict[str, Any]] = []
    for b in budgets:
        audit = run_budget_audit(
            examples,
            tokenizer,
            budget=b,
            languages=["en", "hi", "mr"],
            truncation_strategy="right",
            matching_strategy="shared_prefix",
            render_config=cfg,
            seed=42,
        )
        audits_summary.append(
            {
                "budget": b,
                "config_sha256": audit["config_sha256"],
                "dataset_sha256": audit["dataset_sha256"],
                "tokenization_diagnostics": audit["tokenization_diagnostics"],
                "conventional_truncation": audit["conventional_truncation"]["summary"],
                "mandatory_preserving_truncation": audit["mandatory_preserving_truncation"][
                    "summary"
                ],
                "matched_context": {
                    **audit["matched_context"]["summary"],
                    "infeasible_count": audit["matched_context"]["infeasible_count"],
                    "empty_context_count": audit["matched_context"]["empty_context_count"],
                    "optimality_status_counts": audit["matched_context"][
                        "optimality_status_counts"
                    ],
                    "feasible_budget_violations": audit["matched_context"][
                        "feasible_budget_violations"
                    ],
                    "runtime_ms": audit["matched_context"]["runtime_ms"],
                    "peak_memory_bytes": audit["matched_context"]["peak_memory_bytes"],
                },
            }
        )

    scaling_budget = budgets[len(budgets) // 2]
    algo_scaling = _run_algorithm_scaling(examples, tokenizer, scaling_budget, cfg)

    tok_report_path = write_json(
        out_dir / "tokenizer_and_matching_audit.json",
        {
            "tokenizer_stats": tok_stats,
            "budgets": budgets,
            "budget_audits": audits_summary,
            "algorithm_scaling": algo_scaling,
        },
    )
    print(json.dumps({"tokenizer_audit": str(tok_report_path), "budgets": budgets}, indent=2))

    if args.audit_only:
        return 0

    eval_examples = examples[: min(args.n_eval, len(examples))]
    runner = HuggingFaceCausalLMRunner(args.model, revision=args.revision, device=args.device)
    print(
        f"Loaded {runner.name} (rev={runner.revision}) on device={runner.device}, "
        f"ctx_limit={runner.effective_context_limit}"
    )

    exp_summaries: list[dict[str, Any]] = []
    for idx, b in enumerate(budgets):
        # Run full_context only once (first budget) to avoid redundant GPU/MPS work.
        conds = (
            (
                "full_context",
                "conventional_truncation",
                "mandatory_preserving_truncation",
                "matched_context",
            )
            if idx == 0
            else ("conventional_truncation", "mandatory_preserving_truncation", "matched_context")
        )
        res = run_model_experiment(
            eval_examples,
            tokenizer,
            runner,
            budget=b,
            languages=["en", "hi", "mr"],
            truncation_strategy="right",
            matching_strategy="shared_prefix",
            render_config=cfg,
            scorer=mcq_exact_scorer,
            max_new_tokens=args.max_new_tokens,
            reference_language="en",
            seed=42,
            include_conditions=conds,
        )
        out_file = write_json(out_dir / f"llm_eval_budget_{b}.json", res)
        exp_summaries.append({"budget": b, "path": str(out_file), "statistics": res["statistics"]})
        print(f"Completed budget={b} -> {out_file}")

    write_json(out_dir / "llm_eval_overview.json", {"model": runner.name, "runs": exp_summaries})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
