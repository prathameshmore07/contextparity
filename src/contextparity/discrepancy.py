"""Cross-language information-exposure discrepancy detector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

from contextparity.schemas import (
    AlignedExample,
    DiscrepancyReport,
    MatchResult,
    TruncationResult,
)


def _jaccard(a: set[str], b: set[str]) -> float | None:
    """Return |a ∩ b| / |a ∪ b|, or None when both sets are empty."""
    union = a | b
    if not union:
        return None
    return len(a & b) / len(union)


def detect_truncation_discrepancy(
    example: AlignedExample,
    truncation_results: Mapping[str, TruncationResult],
) -> DiscrepancyReport:
    """Measure cross-language exposure discrepancies from truncation or packing."""
    langs = tuple(sorted(truncation_results.keys()))
    if not langs:
        raise ValueError(f"No truncation results provided for example '{example.example_id}'.")

    sample_res = truncation_results[langs[0]]
    budget = sample_res.budget
    strategy = sample_res.strategy

    per_lang_orig: dict[str, int] = {}
    per_lang_final: dict[str, int] = {}
    per_lang_retention: dict[str, float] = {}
    per_lang_retained_opt: dict[str, set[str]] = {}
    mandatory_violations: dict[str, tuple[str, ...]] = {}
    budget_violations: dict[str, int] = {}

    for lang in langs:
        res = truncation_results[lang]
        variant = example.languages[lang]
        opt_ids = {s.section_id for s in variant.sections if not s.required and s.role == "context"}
        retained_opt = set(res.retained_section_ids) & opt_ids

        per_lang_orig[lang] = res.original_token_count
        per_lang_final[lang] = res.truncated_token_count
        per_lang_retention[lang] = res.information_retention_ratio
        per_lang_retained_opt[lang] = retained_opt

        if res.mandatory_missing_ids:
            mandatory_violations[lang] = res.mandatory_missing_ids
        if res.truncated_token_count > res.budget:
            budget_violations[lang] = res.truncated_token_count - res.budget

    sets_list = [per_lang_retained_opt[lang] for lang in langs]
    common = set.intersection(*sets_list) if sets_list else set()
    union = set.union(*sets_list) if sets_list else set()
    both_empty = len(union) == 0

    asymmetric: dict[str, tuple[str, ...]] = {}
    for sid in sorted(union - common):
        present_in = tuple(lang for lang in langs if sid in per_lang_retained_opt[lang])
        asymmetric[sid] = present_in

    pairwise: dict[str, float | None] = {}
    for l1, l2 in combinations(langs, 2):
        pairwise[f"{l1}:{l2}"] = _jaccard(per_lang_retained_opt[l1], per_lang_retained_opt[l2])

    ret_vals = list(per_lang_retention.values())
    retention_gap = (max(ret_vals) - min(ret_vals)) if ret_vals else 0.0
    parity_ratio: float | None = (len(common) / len(union)) if union else None

    is_consistent = (
        len(asymmetric) == 0 and len(mandatory_violations) == 0 and len(budget_violations) == 0
    )

    return DiscrepancyReport(
        example_id=example.example_id,
        budget=budget,
        strategy=strategy,
        languages=langs,
        per_language_original_tokens=per_lang_orig,
        per_language_final_tokens=per_lang_final,
        per_language_retention=per_lang_retention,
        per_language_retained_sections={
            lang: tuple(sorted(per_lang_retained_opt[lang])) for lang in langs
        },
        common_retained_sections=tuple(sorted(common)),
        union_retained_sections=tuple(sorted(union)),
        asymmetric_sections=asymmetric,
        pairwise_jaccard=pairwise,
        retention_gap=retention_gap,
        exposure_parity_ratio=parity_ratio,
        both_empty=both_empty,
        mandatory_violations=mandatory_violations,
        budget_violations=budget_violations,
        is_consistent=is_consistent,
    )


def detect_match_discrepancy(
    example: AlignedExample,
    match_result: MatchResult,
    original_token_counts: Mapping[str, int] | None = None,
) -> DiscrepancyReport:
    """Verify cross-language consistency for a ContextParity :class:`MatchResult`.

    Reports ``exposure_parity_ratio=None`` and ``both_empty=True`` when zero
    optional context sections were retained (never disguises empty contexts as
    parity ``1.0``).
    """
    langs = match_result.languages
    selected = set(match_result.selected_section_ids)
    ref_lang = langs[0]
    opt_ids = {
        s.section_id
        for s in example.languages[ref_lang].sections
        if not s.required and s.role == "context"
    }
    retained_opt = selected & opt_ids
    both_empty = len(retained_opt) == 0

    per_lang_orig = (
        {lang: original_token_counts[lang] for lang in langs}
        if original_token_counts is not None
        else dict(match_result.per_language_token_counts)
    )
    per_lang_final = dict(match_result.per_language_token_counts)
    per_lang_retention = {lang: match_result.information_retention_ratio for lang in langs}
    per_lang_retained = {lang: tuple(sorted(retained_opt)) for lang in langs}

    pairwise: dict[str, float | None] = {
        f"{l1}:{l2}": (None if both_empty else 1.0) for l1, l2 in combinations(langs, 2)
    }
    mandatory_violations: dict[str, tuple[str, ...]] = {}
    if not match_result.feasible:
        for lang in match_result.infeasible_languages:
            mandatory_violations[lang] = match_result.mandatory_section_ids

    is_consistent = (
        match_result.feasible
        and len(mandatory_violations) == 0
        and len(match_result.budget_violations) == 0
    )

    return DiscrepancyReport(
        example_id=example.example_id,
        budget=match_result.budget,
        strategy=f"match:{match_result.strategy}",
        languages=langs,
        per_language_original_tokens=per_lang_orig,
        per_language_final_tokens=per_lang_final,
        per_language_retention=per_lang_retention,
        per_language_retained_sections=per_lang_retained,
        common_retained_sections=tuple(sorted(retained_opt)),
        union_retained_sections=tuple(sorted(retained_opt)),
        asymmetric_sections={},
        pairwise_jaccard=pairwise,
        retention_gap=0.0,
        exposure_parity_ratio=(None if both_empty else 1.0),
        both_empty=both_empty,
        mandatory_violations=mandatory_violations,
        budget_violations=dict(match_result.budget_violations),
        is_consistent=is_consistent,
    )


def summarize_discrepancies(reports: Sequence[DiscrepancyReport]) -> dict[str, object]:
    """Aggregate summary statistics across a batch of discrepancy reports."""
    if not reports:
        return {
            "num_examples": 0,
            "consistent_rate": 0.0,
            "mean_retention_gap": 0.0,
            "max_retention_gap": 0.0,
            "mean_exposure_parity_ratio": None,
            "non_empty_parity_count": 0,
            "both_empty_count": 0,
            "examples_with_asymmetry": 0,
            "examples_with_mandatory_violations": 0,
            "examples_with_budget_violations": 0,
            "mean_retention_by_language": {},
        }

    n = len(reports)
    lang_totals: dict[str, float] = {}
    lang_counts: dict[str, int] = {}
    parity_vals: list[float] = []
    both_empty_count = 0

    for rep in reports:
        if rep.exposure_parity_ratio is not None:
            parity_vals.append(rep.exposure_parity_ratio)
        if rep.both_empty:
            both_empty_count += 1
        for lang, val in rep.per_language_retention.items():
            lang_totals[lang] = lang_totals.get(lang, 0.0) + val
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    return {
        "num_examples": n,
        "consistent_rate": sum(1 for r in reports if r.is_consistent) / n,
        "mean_retention_gap": sum(r.retention_gap for r in reports) / n,
        "max_retention_gap": max(r.retention_gap for r in reports),
        "mean_exposure_parity_ratio": (
            sum(parity_vals) / len(parity_vals) if parity_vals else None
        ),
        "non_empty_parity_count": len(parity_vals),
        "both_empty_count": both_empty_count,
        "examples_with_asymmetry": sum(1 for r in reports if r.asymmetric_sections),
        "examples_with_mandatory_violations": sum(1 for r in reports if r.mandatory_violations),
        "examples_with_budget_violations": sum(1 for r in reports if r.budget_violations),
        "mean_retention_by_language": {
            lang: lang_totals[lang] / lang_counts[lang] for lang in sorted(lang_totals)
        },
    }
