"""Command-line interface for ContextParity."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from contextparity.dataset import load_dataset, validate_dataset
from contextparity.discrepancy import detect_truncation_discrepancy, summarize_discrepancies
from contextparity.evaluation import export_audit_bundle, run_budget_audit
from contextparity.matching import match_context
from contextparity.schemas import (
    MatchingStrategy,
    RenderConfig,
    TruncationStrategy,
    WeightPolicy,
)
from contextparity.tokenization import load_tokenizer
from contextparity.truncation import simulate_example_truncation


def _parse_languages(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _cmd_validate(args: argparse.Namespace) -> int:
    examples = load_dataset(args.dataset)
    report = validate_dataset(
        examples,
        required_languages=_parse_languages(args.languages),
        strict_provenance=args.strict_provenance,
        strict_weights=args.strict_weights,
    )
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    return 0 if report.valid else 1


def _cmd_simulate(args: argparse.Namespace) -> int:
    examples = load_dataset(args.dataset)
    tokenizer = load_tokenizer(args.tokenizer, revision=args.revision)
    langs = _parse_languages(args.languages)
    cfg = RenderConfig(
        use_chat_template=not args.no_chat_template,
        add_generation_prompt=not args.no_generation_prompt,
    )
    reports = []
    for ex in examples:
        res = simulate_example_truncation(
            ex,
            tokenizer,
            args.budget,
            strategy=args.strategy,
            languages=langs,
            render_config=cfg,
        )
        reports.append(detect_truncation_discrepancy(ex, res))
    payload = {
        "tokenizer": tokenizer.name,
        "is_exact_model_tokenizer": tokenizer.is_exact_model_tokenizer,
        "budget": args.budget,
        "strategy": args.strategy,
        "summary": summarize_discrepancies(reports),
        "per_example": [r.model_dump() for r in reports],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    examples = load_dataset(args.dataset)
    tokenizer = load_tokenizer(args.tokenizer, revision=args.revision)
    langs = _parse_languages(args.languages)
    cfg = RenderConfig(
        use_chat_template=not args.no_chat_template,
        add_generation_prompt=not args.no_generation_prompt,
    )
    results = []
    for ex in examples:
        m = match_context(
            ex,
            tokenizer,
            args.budget,
            strategy=args.strategy,
            languages=langs,
            render_config=cfg,
            weight_policy=args.weight_policy,
            assume_monotone=args.assume_monotone,
            include_rendered_prompts=False,
        )
        results.append(m.model_dump())
    print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    examples = load_dataset(args.dataset)
    tokenizer = load_tokenizer(args.tokenizer, revision=args.revision)
    langs = _parse_languages(args.languages)
    cfg = RenderConfig(
        use_chat_template=not args.no_chat_template,
        add_generation_prompt=not args.no_generation_prompt,
    )
    audit = run_budget_audit(
        examples,
        tokenizer,
        budget=args.budget,
        languages=langs,
        truncation_strategy=args.truncation_strategy,
        matching_strategy=args.matching_strategy,
        weight_policy=args.weight_policy,
        render_config=cfg,
        seed=args.seed,
    )
    if args.output_dir:
        paths = export_audit_bundle(audit, args.output_dir)
        print(
            json.dumps(
                {
                    "audit_report": str(paths["audit_report"]),
                    "matched_dataset": str(paths["matched_dataset"]),
                    "conventional_truncation": audit["conventional_truncation"]["summary"],
                    "mandatory_preserving_truncation": audit["mandatory_preserving_truncation"][
                        "summary"
                    ],
                    "matched_context": audit["matched_context"]["summary"],
                    "infeasible_count": audit["matched_context"]["infeasible_count"],
                    "optimality_status_counts": audit["matched_context"][
                        "optimality_status_counts"
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        summary_only = {k: v for k, v in audit.items() if k != "matched_dataset_rows"}
        print(json.dumps(summary_only, indent=2, ensure_ascii=False))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg_data: dict[str, Any] = yaml.safe_load(f)

    examples = load_dataset(cfg_data["dataset_path"])
    tokenizer = load_tokenizer(
        cfg_data.get("tokenizer", "utf8_bytes"),
        revision=cfg_data.get("tokenizer_revision"),
    )
    langs = cfg_data.get("languages")
    render_cfg = RenderConfig(
        use_chat_template=bool(cfg_data.get("use_chat_template", True)),
        add_generation_prompt=bool(cfg_data.get("add_generation_prompt", True)),
    )
    trunc_strat: TruncationStrategy = cfg_data.get("truncation_strategy", "right")
    match_strat: MatchingStrategy = cfg_data.get("matching_strategy", "shared_prefix")
    weight_policy: WeightPolicy = cfg_data.get("weight_policy", "error")
    seed = int(cfg_data.get("seed", 42))
    out_dir = Path(cfg_data.get("output_dir", "results/run"))
    budgets = cfg_data.get("budgets", [1024])

    all_summaries = []
    for b in budgets:
        audit = run_budget_audit(
            examples,
            tokenizer,
            budget=int(b),
            languages=langs,
            truncation_strategy=trunc_strat,
            matching_strategy=match_strat,
            weight_policy=weight_policy,
            render_config=render_cfg,
            seed=seed,
        )
        export_audit_bundle(audit, out_dir / f"budget_{int(b)}")
        all_summaries.append(
            {
                "budget": int(b),
                "truncation_consistent_rate": audit["conventional_truncation"]["summary"][
                    "consistent_rate"
                ],
                "truncation_mean_retention_gap": audit["conventional_truncation"]["summary"][
                    "mean_retention_gap"
                ],
                "truncation_mandatory_violations": audit["conventional_truncation"]["summary"][
                    "examples_with_mandatory_violations"
                ],
                "mandatory_preserving_mean_retention_gap": audit["mandatory_preserving_truncation"][
                    "summary"
                ]["mean_retention_gap"],
                "matched_consistent_rate": audit["matched_context"]["summary"]["consistent_rate"],
                "matched_infeasible_count": audit["matched_context"]["infeasible_count"],
                "matched_empty_context_count": audit["matched_context"]["empty_context_count"],
                "matched_optimality_status_counts": audit["matched_context"][
                    "optimality_status_counts"
                ],
                "matched_mean_retention_by_language": audit["matched_context"]["summary"][
                    "mean_retention_by_language"
                ],
            }
        )
    print(json.dumps({"output_dir": str(out_dir), "budgets": all_summaries}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contextparity",
        description=(
            "Detect, measure, and control unequal information exposure from "
            "language-dependent tokenization and context truncation."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser(
        "validate", help="Validate aligned multilingual dataset schema & provenance."
    )
    p_val.add_argument("dataset", help="Path to JSONL or JSON dataset.")
    p_val.add_argument("--languages", help="Comma-separated required language codes.")
    p_val.add_argument(
        "--strict-provenance", action="store_true", help="Fail on unverified translations."
    )
    p_val.add_argument(
        "--strict-weights", action="store_true", help="Fail on differing section weights."
    )
    p_val.set_defaults(func=_cmd_validate)

    p_sim = sub.add_parser(
        "simulate", help="Simulate conventional truncation and report discrepancies."
    )
    p_sim.add_argument("dataset", help="Path to JSONL or JSON dataset.")
    p_sim.add_argument("--budget", type=int, required=True, help="Exact formatted token budget.")
    p_sim.add_argument("--tokenizer", default="utf8_bytes", help="utf8_bytes or hf:<repo_id>.")
    p_sim.add_argument("--revision", default=None, help="Optional HF tokenizer revision hash.")
    p_sim.add_argument("--languages", help="Comma-separated language codes.")
    p_sim.add_argument(
        "--strategy",
        choices=["right", "left", "middle_out", "head_tail"],
        default="right",
    )
    p_sim.add_argument("--no-chat-template", action="store_true")
    p_sim.add_argument("--no-generation-prompt", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate)

    p_match = sub.add_parser("match", help="Run constrained cross-language context matching.")
    p_match.add_argument("dataset", help="Path to JSONL or JSON dataset.")
    p_match.add_argument("--budget", type=int, required=True, help="Exact formatted token budget.")
    p_match.add_argument("--tokenizer", default="utf8_bytes", help="utf8_bytes or hf:<repo_id>.")
    p_match.add_argument("--revision", default=None, help="Optional HF tokenizer revision hash.")
    p_match.add_argument("--languages", help="Comma-separated language codes.")
    p_match.add_argument(
        "--strategy",
        choices=["shared_prefix", "exact_subset", "exhaustive", "greedy_weighted"],
        default="shared_prefix",
    )
    p_match.add_argument(
        "--weight-policy",
        choices=["error", "reference", "mean"],
        default="error",
    )
    p_match.add_argument("--assume-monotone", action="store_true")
    p_match.add_argument("--no-chat-template", action="store_true")
    p_match.add_argument("--no-generation-prompt", action="store_true")
    p_match.set_defaults(func=_cmd_match)

    p_audit = sub.add_parser(
        "audit", help="Run full A/B/C/D audit & export matched dataset + audit JSON."
    )
    p_audit.add_argument("dataset", help="Path to JSONL or JSON dataset.")
    p_audit.add_argument("--budget", type=int, required=True, help="Exact formatted token budget.")
    p_audit.add_argument("--tokenizer", default="utf8_bytes", help="utf8_bytes or hf:<repo_id>.")
    p_audit.add_argument("--revision", default=None, help="Optional HF tokenizer revision hash.")
    p_audit.add_argument("--languages", help="Comma-separated language codes.")
    p_audit.add_argument(
        "--truncation-strategy",
        choices=["right", "left", "middle_out", "head_tail"],
        default="right",
    )
    p_audit.add_argument(
        "--matching-strategy",
        choices=["shared_prefix", "exact_subset", "exhaustive", "greedy_weighted"],
        default="shared_prefix",
    )
    p_audit.add_argument(
        "--weight-policy",
        choices=["error", "reference", "mean"],
        default="error",
    )
    p_audit.add_argument("--output-dir", help="Directory for audit_report.json & matched JSONL.")
    p_audit.add_argument("--seed", type=int, default=42)
    p_audit.add_argument("--no-chat-template", action="store_true")
    p_audit.add_argument("--no-generation-prompt", action="store_true")
    p_audit.set_defaults(func=_cmd_audit)

    p_eval = sub.add_parser(
        "evaluate", help="Run a reproducible multi-budget audit from YAML config."
    )
    p_eval.add_argument("--config", required=True, help="Path to experiment YAML config.")
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result: int = args.func(args)
        return result
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
