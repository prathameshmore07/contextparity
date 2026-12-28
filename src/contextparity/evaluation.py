"""Experiment runner comparing Conditions A, B, C, and D with exact token-ID execution."""

from __future__ import annotations

import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from contextparity.dataset import validate_dataset
from contextparity.discrepancy import (
    detect_match_discrepancy,
    detect_truncation_discrepancy,
    summarize_discrepancies,
)
from contextparity.inference import HuggingFaceCausalLMRunner, ModelRunner
from contextparity.matching import match_context
from contextparity.schemas import (
    AlignedExample,
    DiscrepancyReport,
    EvaluationCondition,
    MatchingStrategy,
    MatchResult,
    OptimalityStatus,
    PredictionRecord,
    RenderConfig,
    TruncationStrategy,
    WeightPolicy,
)
from contextparity.stats import exact_match_score, summarize_paired_conditions
from contextparity.tokenization import (
    HuggingFaceTokenizerAdapter,
    TokenizerAdapter,
    build_prompt,
    measure_non_additivity,
)
from contextparity.truncation import (
    simulate_example_truncation,
    simulate_mandatory_preserving_example,
)
from contextparity.utils import content_sha256, profile_block, set_seed, write_json, write_jsonl


def _environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except ImportError:
        info["torch"] = None
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None
    return info


def run_budget_audit(
    examples: Sequence[AlignedExample],
    tokenizer: TokenizerAdapter,
    *,
    budget: int,
    languages: Sequence[str] | None = None,
    truncation_strategy: TruncationStrategy = "right",
    matching_strategy: MatchingStrategy = "shared_prefix",
    weight_policy: WeightPolicy = "error",
    render_config: RenderConfig | None = None,
    assume_monotone: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full audit across B (conventional trunc), C (mandatory-preserving), and D (matched)."""
    set_seed(seed)
    cfg = render_config or RenderConfig()
    target_langs = (
        list(languages)
        if languages is not None
        else sorted({lang for ex in examples for lang in ex.languages})
    )

    validation = validate_dataset(examples, required_languages=target_langs)

    additivity_audits: list[dict[str, Any]] = []
    trunc_reports: list[DiscrepancyReport] = []
    mand_reports: list[DiscrepancyReport] = []
    match_reports: list[DiscrepancyReport] = []
    match_results: list[MatchResult] = []
    matched_dataset_rows: list[dict[str, Any]] = []
    ambiguous_span_count = 0
    system_folded_count = 0

    orig_counts_by_ex: dict[str, dict[str, int]] = {}
    with profile_block(track_memory=True) as trunc_prof:
        for ex in examples:
            ex_orig: dict[str, int] = {}
            for lang in target_langs:
                fp = build_prompt(ex.languages[lang], tokenizer, render_config=cfg)
                if not fp.spans_unambiguous:
                    ambiguous_span_count += 1
                if fp.system_role_folded:
                    system_folded_count += 1
                audit = measure_non_additivity(
                    ex.example_id, ex.languages[lang], tokenizer, render_config=cfg
                )
                additivity_audits.append(audit.model_dump())
                ex_orig[lang] = audit.exact_full_token_count
            orig_counts_by_ex[ex.example_id] = ex_orig

            trunc_res = simulate_example_truncation(
                ex,
                tokenizer,
                budget,
                strategy=truncation_strategy,
                languages=target_langs,
                render_config=cfg,
            )
            trunc_reports.append(detect_truncation_discrepancy(ex, trunc_res))

            mand_res = simulate_mandatory_preserving_example(
                ex, tokenizer, budget, languages=target_langs, render_config=cfg
            )
            mand_reports.append(detect_truncation_discrepancy(ex, mand_res))

    with profile_block(track_memory=True) as match_prof:
        for ex in examples:
            m_res = match_context(
                ex,
                tokenizer,
                budget,
                strategy=matching_strategy,
                languages=target_langs,
                render_config=cfg,
                weight_policy=weight_policy,
                assume_monotone=assume_monotone,
                include_rendered_prompts=True,
            )
            match_results.append(m_res)
            match_reports.append(
                detect_match_discrepancy(ex, m_res, orig_counts_by_ex[ex.example_id])
            )

            selected_set = set(m_res.selected_section_ids)
            lang_payload: dict[str, Any] = {}
            for lang in target_langs:
                var = ex.languages[lang]
                kept_secs = [
                    s.model_dump() for s in var.ordered_sections() if s.section_id in selected_set
                ]
                lang_payload[lang] = {
                    "language": lang,
                    "sections": kept_secs,
                    "reference_answer": var.reference_answer,
                    "provenance": var.provenance,
                    "rendered_prompt": (
                        m_res.rendered_prompts[lang].formatted_text
                        if m_res.feasible and lang in m_res.rendered_prompts
                        else None
                    ),
                    "exact_token_count": m_res.per_language_token_counts[lang],
                }
            matched_dataset_rows.append(
                {
                    "example_id": ex.example_id,
                    "document_id": ex.document_id,
                    "domain": ex.domain,
                    "budget": budget,
                    "matching_strategy": matching_strategy,
                    "feasible": m_res.feasible,
                    "optimality_proven": m_res.optimality_proven,
                    "optimality_status": m_res.optimality_status,
                    "infeasibility_status": m_res.infeasibility_status,
                    "infeasibility_reason": m_res.infeasibility_reason,
                    "selected_section_ids": list(m_res.selected_section_ids),
                    "dropped_section_ids": list(m_res.dropped_section_ids),
                    "empty_context_retained": m_res.empty_context_retained,
                    "information_retention_ratio": m_res.information_retention_ratio,
                    "answer_evidence_retention": m_res.answer_evidence_retention,
                    "languages": lang_payload,
                }
            )

    non_additive_count = sum(1 for a in additivity_audits if not a["is_additive"])
    deltas = [a["additivity_delta"] for a in additivity_audits]
    status_counts: dict[str, int] = {}
    for m in match_results:
        status_counts[m.optimality_status] = status_counts.get(m.optimality_status, 0) + 1

    tok_revision = (
        tokenizer.revision if isinstance(tokenizer, HuggingFaceTokenizerAdapter) else None
    )
    config_snapshot = {
        "seed": seed,
        "budget": budget,
        "languages": target_langs,
        "tokenizer": tokenizer.name,
        "tokenizer_revision": tok_revision,
        "is_exact_model_tokenizer": tokenizer.is_exact_model_tokenizer,
        "is_guaranteed_monotone": tokenizer.is_guaranteed_monotone,
        "truncation_strategy": truncation_strategy,
        "matching_strategy": matching_strategy,
        "weight_policy": weight_policy,
        "assume_monotone": assume_monotone,
        "render_config": cfg.model_dump(),
    }

    return {
        "environment": _environment_info(),
        "config": config_snapshot,
        "config_sha256": content_sha256(config_snapshot),
        "dataset_sha256": content_sha256([ex.model_dump(mode="json") for ex in examples]),
        "validation": validation.model_dump(),
        "tokenization_diagnostics": {
            "total_prompts_checked": len(additivity_audits),
            "non_additive_prompts": non_additive_count,
            "min_additivity_delta": min(deltas) if deltas else 0,
            "max_additivity_delta": max(deltas) if deltas else 0,
            "mean_additivity_delta": float(np.mean(deltas)) if deltas else 0.0,
            "ambiguous_span_prompts": ambiguous_span_count,
            "system_role_folded_prompts": system_folded_count,
        },
        "conventional_truncation": {
            "summary": summarize_discrepancies(trunc_reports),
            "runtime_ms": trunc_prof.runtime_ms,
            "peak_memory_bytes": trunc_prof.peak_memory_bytes,
            "per_example": [r.model_dump() for r in trunc_reports],
        },
        "mandatory_preserving_truncation": {
            "summary": summarize_discrepancies(mand_reports),
            "per_example": [r.model_dump() for r in mand_reports],
        },
        "matched_context": {
            "summary": summarize_discrepancies(match_reports),
            "infeasible_count": sum(1 for m in match_results if not m.feasible),
            "infeasible_example_ids": [m.example_id for m in match_results if not m.feasible],
            "empty_context_count": sum(1 for m in match_results if m.empty_context_retained),
            "optimality_proven_count": sum(1 for m in match_results if m.optimality_proven),
            "optimality_status_counts": status_counts,
            "order_preserved_count": sum(1 for m in match_results if m.order_preserved),
            "feasible_budget_violations": sum(
                len(m.budget_violations) for m in match_results if m.feasible
            ),
            "total_verification_calls": sum(m.verification_calls for m in match_results),
            "total_nodes_visited": sum(m.nodes_visited for m in match_results),
            "runtime_ms": match_prof.runtime_ms,
            "peak_memory_bytes": match_prof.peak_memory_bytes,
            "per_example": [r.model_dump() for r in match_reports],
        },
        "matched_dataset_rows": matched_dataset_rows,
    }


def run_model_experiment(
    examples: Sequence[AlignedExample],
    tokenizer: TokenizerAdapter,
    runner: ModelRunner,
    *,
    budget: int,
    languages: Sequence[str] | None = None,
    truncation_strategy: TruncationStrategy = "right",
    matching_strategy: MatchingStrategy = "shared_prefix",
    weight_policy: WeightPolicy = "error",
    render_config: RenderConfig | None = None,
    scorer: Callable[[str, str | None], bool | None] = exact_match_score,
    max_new_tokens: int = 32,
    effective_context_limit: int | None = None,
    reference_language: str = "en",
    seed: int = 42,
    include_conditions: Sequence[EvaluationCondition] = (
        "full_context",
        "conventional_truncation",
        "mandatory_preserving_truncation",
        "matched_context",
    ),
) -> dict[str, Any]:
    """Compare Conditions A/B/C/D passing exact verified token IDs to HF runners."""
    set_seed(seed)
    cfg = render_config or RenderConfig()
    target_langs = (
        list(languages)
        if languages is not None
        else sorted({lang for ex in examples for lang in ex.languages})
    )
    cond_set = set(include_conditions)
    hf_runner: HuggingFaceCausalLMRunner | None = (
        runner if isinstance(runner, HuggingFaceCausalLMRunner) else None
    )
    ctx_limit = (
        effective_context_limit
        if effective_context_limit is not None
        else (hf_runner.effective_context_limit if hf_runner is not None else None)
    )

    records: list[PredictionRecord] = []
    records_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _run_one(
        *,
        ex: AlignedExample,
        condition: EvaluationCondition,
        language: str,
        cond_budget: int | None,
        prompt_text: str,
        token_ids: tuple[int, ...],
        attention_mask: tuple[int, ...],
        reference: str | None,
        retention: float,
        partial_retention: float,
        ev_retention: float | None,
        empty_ctx: bool,
        mandatory_ok: bool,
        budget_violated: bool,
        infeasible: bool = False,
        opt_status: OptimalityStatus | None = None,
    ) -> None:
        tok_count = len(token_ids)
        exceeded = ctx_limit is not None and (tok_count + max_new_tokens > ctx_limit)
        if infeasible or exceeded:
            pred_text = ""
            corr: bool | None = None
            lat_ms = 0.0
        else:
            t0 = time.perf_counter()
            if hf_runner is not None and token_ids:
                pred_text = hf_runner.generate_from_token_ids(
                    token_ids,
                    attention_mask=attention_mask if attention_mask else None,
                    max_new_tokens=max_new_tokens,
                )
            else:
                pred_text = runner.generate(prompt_text, max_new_tokens=max_new_tokens)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            corr = scorer(pred_text, reference)

        rec = PredictionRecord(
            example_id=ex.example_id,
            document_id=ex.document_id,
            condition=condition,
            language=language,
            budget=cond_budget,
            model_name=runner.name,
            prompt_token_count=tok_count,
            reserved_output_tokens=max_new_tokens,
            effective_context_limit=ctx_limit,
            context_limit_exceeded=exceeded,
            prediction_text=pred_text,
            reference_answer=reference,
            correct=corr,
            score=(1.0 if corr is True else (0.0 if corr is False else None)),
            information_retention_ratio=retention,
            partial_retention_ratio=partial_retention,
            answer_evidence_retention=ev_retention,
            empty_context_retained=empty_ctx,
            mandatory_preserved=mandatory_ok,
            budget_violated=budget_violated,
            infeasible=infeasible,
            optimality_status=opt_status,
            latency_ms=lat_ms,
        )
        records.append(rec)
        records_by_key[(condition, language, ex.example_id)] = rec.model_dump()

    for ex in examples:
        # Condition A: Full context (no budget constraint).
        if "full_context" in cond_set:
            for lang in target_langs:
                var = ex.languages[lang]
                fp = build_prompt(var, tokenizer, render_config=cfg)
                _run_one(
                    ex=ex,
                    condition="full_context",
                    language=lang,
                    cond_budget=None,
                    prompt_text=fp.formatted_text,
                    token_ids=fp.token_ids,
                    attention_mask=fp.attention_mask,
                    reference=var.reference_answer,
                    retention=1.0,
                    partial_retention=1.0,
                    ev_retention=(1.0 if ex.evidence_section_ids else None),
                    empty_ctx=False,
                    mandatory_ok=True,
                    budget_violated=False,
                )

        # Condition B: Conventional token-based truncation.
        if "conventional_truncation" in cond_set:
            trunc_map = simulate_example_truncation(
                ex,
                tokenizer,
                budget,
                strategy=truncation_strategy,
                languages=target_langs,
                render_config=cfg,
            )
            for lang in target_langs:
                var = ex.languages[lang]
                tr = trunc_map[lang]
                _run_one(
                    ex=ex,
                    condition="conventional_truncation",
                    language=lang,
                    cond_budget=budget,
                    prompt_text=tr.rendered_text,
                    token_ids=tr.token_ids,
                    attention_mask=tr.attention_mask,
                    reference=var.reference_answer,
                    retention=tr.information_retention_ratio,
                    partial_retention=tr.partial_retention_ratio,
                    ev_retention=tr.answer_evidence_retention,
                    empty_ctx=tr.empty_context_retained,
                    mandatory_ok=(len(tr.mandatory_missing_ids) == 0),
                    budget_violated=tr.budget_violated,
                )

        # Condition C: Mandatory-preserving independent packing.
        if "mandatory_preserving_truncation" in cond_set:
            mand_map = simulate_mandatory_preserving_example(
                ex, tokenizer, budget, languages=target_langs, render_config=cfg
            )
            for lang in target_langs:
                var = ex.languages[lang]
                tr = mand_map[lang]
                _run_one(
                    ex=ex,
                    condition="mandatory_preserving_truncation",
                    language=lang,
                    cond_budget=budget,
                    prompt_text=tr.rendered_text,
                    token_ids=tr.token_ids,
                    attention_mask=tr.attention_mask,
                    reference=var.reference_answer,
                    retention=tr.information_retention_ratio,
                    partial_retention=tr.partial_retention_ratio,
                    ev_retention=tr.answer_evidence_retention,
                    empty_ctx=tr.empty_context_retained,
                    mandatory_ok=(len(tr.mandatory_missing_ids) == 0),
                    budget_violated=tr.budget_violated,
                    infeasible=tr.budget_violated,
                )

        # Condition D: ContextParity matched-information evaluation.
        if "matched_context" in cond_set:
            m_res = match_context(
                ex,
                tokenizer,
                budget,
                strategy=matching_strategy,
                languages=target_langs,
                render_config=cfg,
                weight_policy=weight_policy,
                include_rendered_prompts=True,
            )
            for lang in target_langs:
                var = ex.languages[lang]
                fp_opt = m_res.rendered_prompts.get(lang)
                _run_one(
                    ex=ex,
                    condition="matched_context",
                    language=lang,
                    cond_budget=budget,
                    prompt_text=(fp_opt.formatted_text if m_res.feasible and fp_opt else ""),
                    token_ids=(fp_opt.token_ids if m_res.feasible and fp_opt else ()),
                    attention_mask=(fp_opt.attention_mask if m_res.feasible and fp_opt else ()),
                    reference=var.reference_answer,
                    retention=m_res.information_retention_ratio,
                    partial_retention=m_res.information_retention_ratio,
                    ev_retention=m_res.answer_evidence_retention,
                    empty_ctx=m_res.empty_context_retained,
                    mandatory_ok=m_res.feasible,
                    budget_violated=(lang in m_res.budget_violations),
                    infeasible=(not m_res.feasible),
                    opt_status=m_res.optimality_status,
                )

    stats_summary = summarize_paired_conditions(
        records_by_key,
        languages=target_langs,
        conditions=list(include_conditions),
        reference_language=reference_language,
        seed=seed,
    )

    return {
        "environment": _environment_info(),
        "model_name": runner.name,
        "model_revision": hf_runner.revision if hf_runner is not None else None,
        "tokenizer_name": tokenizer.name,
        "tokenizer_revision": (
            tokenizer.revision if isinstance(tokenizer, HuggingFaceTokenizerAdapter) else None
        ),
        "effective_context_limit": ctx_limit,
        "max_new_tokens": max_new_tokens,
        "budget": budget,
        "truncation_strategy": truncation_strategy,
        "matching_strategy": matching_strategy,
        "weight_policy": weight_policy,
        "languages": target_langs,
        "seed": seed,
        "dataset_sha256": content_sha256([ex.model_dump(mode="json") for ex in examples]),
        "statistics": stats_summary,
        "predictions": [r.model_dump() for r in records],
    }


def export_audit_bundle(audit: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Write matched dataset JSONL and full JSON audit report to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    matched_rows = audit.get("matched_dataset_rows", [])
    report_payload = {k: v for k, v in audit.items() if k != "matched_dataset_rows"}

    matched_path = write_jsonl(out / "matched_dataset.jsonl", matched_rows)
    report_path = write_json(out / "audit_report.json", report_payload)
    return {"matched_dataset": matched_path, "audit_report": report_path}
