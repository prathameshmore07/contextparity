"""Conventional truncation and mandatory-preserving packing simulators."""

from __future__ import annotations

from collections.abc import Sequence

from contextparity.schemas import (
    AlignedExample,
    LocalizedVariant,
    RenderConfig,
    SectionSpan,
    TruncationResult,
    TruncationStrategy,
)
from contextparity.tokenization import (
    TokenizerAdapter,
    build_prompt,
    truncate_formatted_prompt,
)


def _compute_span_coverages(
    *,
    formatted_text: str,
    section_spans: Sequence[SectionSpan],
    kept_token_indices: Sequence[int],
    all_token_offsets: Sequence[tuple[int, int]],
    offset_mapping_exact: bool,
    rendered_text: str,
) -> dict[str, float]:
    """Compute fraction of characters completely retained for each section span."""
    coverages: dict[str, float] = {}
    if not offset_mapping_exact:
        for span in section_spans:
            seg = formatted_text[span.char_start : span.char_end]
            if not seg:
                coverages[span.section_id] = 1.0
            else:
                coverages[span.section_id] = 1.0 if seg in rendered_text else 0.0
        return coverages

    n_chars = len(formatted_text)
    total_refs = [0] * n_chars
    kept_refs = [0] * n_chars
    kept_set = set(kept_token_indices)

    for tok_idx, (start, end) in enumerate(all_token_offsets):
        if start >= end:
            continue
        lo = max(0, start)
        hi = min(n_chars, end)
        is_kept = tok_idx in kept_set
        for pos in range(lo, hi):
            total_refs[pos] += 1
            if is_kept:
                kept_refs[pos] += 1

    for span in section_spans:
        length = span.char_end - span.char_start
        if length <= 0:
            coverages[span.section_id] = 1.0
            continue
        intact = 0
        for pos in range(span.char_start, min(n_chars, span.char_end)):
            if total_refs[pos] == 0:
                continue
            if kept_refs[pos] == total_refs[pos]:
                intact += 1
        coverages[span.section_id] = intact / length
    return coverages


def _evidence_retention(
    evidence_ids: Sequence[str],
    retained_set: set[str],
) -> float | None:
    if not evidence_ids:
        return None
    hits = sum(1 for eid in evidence_ids if eid in retained_set)
    return hits / len(evidence_ids)


def simulate_variant_truncation(
    example_id: str,
    variant: LocalizedVariant,
    tokenizer: TokenizerAdapter,
    budget: int,
    strategy: TruncationStrategy = "right",
    *,
    head_ratio: float = 0.5,
    render_config: RenderConfig | None = None,
    evidence_section_ids: Sequence[str] = (),
) -> TruncationResult:
    """Simulate conventional token-based truncation on a single language variant.

    Always uses the exact canonical formatted prompt token IDs and checks
    post-truncation budget compliance.
    """
    if budget < 0:
        raise ValueError(f"Budget must be non-negative, got {budget}.")

    cfg = render_config or RenderConfig()
    prompt = build_prompt(variant, tokenizer, render_config=cfg)
    raw = truncate_formatted_prompt(prompt, tokenizer, budget, strategy, head_ratio=head_ratio)

    # For canonical chat-template prompts, special tokens are already embedded in formatted_text.
    add_special = (not prompt.canonical_chat_template_ids) and prompt.add_special_tokens
    _, all_offsets, exact_offsets = tokenizer.encode_with_offsets(
        prompt.formatted_text, add_special_tokens=add_special
    )
    # Only trust offsets when aligned 1:1 with the canonical token_ids length.
    if exact_offsets and len(all_offsets) != len(prompt.token_ids):
        exact_offsets = False
        all_offsets = []

    coverages = _compute_span_coverages(
        formatted_text=prompt.formatted_text,
        section_spans=prompt.section_spans,
        kept_token_indices=raw.kept_token_indices,
        all_token_offsets=all_offsets,
        offset_mapping_exact=exact_offsets,
        rendered_text=raw.text,
    )

    retained: list[str] = []
    partial: list[str] = []
    dropped: list[str] = []
    mandatory_missing: list[str] = []

    opt_total = 0.0
    opt_retained = 0.0
    opt_partial = 0.0
    has_optional_ctx = False
    retained_opt_count = 0

    for sec in variant.ordered_sections():
        cov = coverages.get(sec.section_id, 0.0)
        if cov >= 1.0 - 1e-12:
            retained.append(sec.section_id)
        elif cov <= 1e-12:
            dropped.append(sec.section_id)
        else:
            partial.append(sec.section_id)

        if sec.required and cov < 1.0 - 1e-12:
            mandatory_missing.append(sec.section_id)

        if not sec.required and sec.role == "context":
            has_optional_ctx = True
            opt_total += sec.weight
            if cov >= 1.0 - 1e-12:
                opt_retained += sec.weight
                retained_opt_count += 1
            opt_partial += sec.weight * cov

    if opt_total > 0.0:
        retention_ratio = opt_retained / opt_total
        partial_ratio = opt_partial / opt_total
    else:
        retention_ratio = 1.0
        partial_ratio = 1.0

    retained_set = set(retained)
    attention_mask = (1,) * len(raw.token_ids)

    return TruncationResult(
        example_id=example_id,
        language=variant.language,
        strategy=strategy,
        budget=budget,
        original_token_count=raw.original_token_count,
        truncated_token_count=raw.truncated_token_count,
        was_truncated=(raw.original_token_count > raw.truncated_token_count),
        budget_violated=(raw.truncated_token_count > budget),
        offset_mapping_exact=exact_offsets,
        spans_unambiguous=prompt.spans_unambiguous,
        retained_section_ids=tuple(retained),
        partial_section_ids=tuple(partial),
        dropped_section_ids=tuple(dropped),
        mandatory_missing_ids=tuple(mandatory_missing),
        section_char_coverage=coverages,
        information_retention_ratio=retention_ratio,
        partial_retention_ratio=partial_ratio,
        answer_evidence_retention=_evidence_retention(evidence_section_ids, retained_set),
        empty_context_retained=(
            has_optional_ctx and retained_opt_count == 0 and opt_partial <= 1e-12
        ),
        rendered_text=raw.text,
        token_ids=raw.token_ids,
        attention_mask=attention_mask,
    )


def simulate_mandatory_preserving_variant(
    example_id: str,
    variant: LocalizedVariant,
    tokenizer: TokenizerAdapter,
    budget: int,
    *,
    render_config: RenderConfig | None = None,
    evidence_section_ids: Sequence[str] = (),
) -> TruncationResult:
    """Condition C: preserve mandatory sections and independently pack optional context.

    For a single language, keeps ALL required sections (``instruction``, ``query``,
    ``designated``) and takes the longest feasible prefix of optional ``context``
    sections in canonical document order that fits within ``budget`` on the exact
    complete formatted prompt.

    Isolates the effect of *protecting mandatory sections* from the effect of
    *cross-language information-exposure matching*.
    """
    if budget < 0:
        raise ValueError(f"Budget must be non-negative, got {budget}.")

    cfg = render_config or RenderConfig()
    ordered = variant.ordered_sections()
    full_prompt = build_prompt(variant, tokenizer, render_config=cfg)
    mandatory = [s for s in ordered if s.required]
    optional = [s for s in ordered if not s.required and s.role == "context"]
    mandatory_ids = {s.section_id for s in mandatory}

    mandatory_prompt = build_prompt(
        variant, tokenizer, selected_section_ids=mandatory_ids, render_config=cfg
    )
    if mandatory_prompt.token_count > budget:
        opt_ids = tuple(s.section_id for s in optional)
        return TruncationResult(
            example_id=example_id,
            language=variant.language,
            strategy="mandatory_preserving",
            budget=budget,
            original_token_count=full_prompt.token_count,
            truncated_token_count=mandatory_prompt.token_count,
            was_truncated=False,
            budget_violated=True,
            offset_mapping_exact=True,
            spans_unambiguous=mandatory_prompt.spans_unambiguous,
            retained_section_ids=tuple(s.section_id for s in mandatory),
            partial_section_ids=(),
            dropped_section_ids=opt_ids,
            mandatory_missing_ids=(),
            section_char_coverage={s.section_id: (1.0 if s.required else 0.0) for s in ordered},
            information_retention_ratio=0.0 if optional else 1.0,
            partial_retention_ratio=0.0 if optional else 1.0,
            answer_evidence_retention=_evidence_retention(evidence_section_ids, mandatory_ids),
            empty_context_retained=bool(optional),
            rendered_text=mandatory_prompt.formatted_text,
            token_ids=mandatory_prompt.token_ids,
            attention_mask=mandatory_prompt.attention_mask,
        )

    chosen_opt: list[str] = []
    chosen_prompt = mandatory_prompt
    for p in range(len(optional), -1, -1):
        opt_slice = [s.section_id for s in optional[:p]]
        cand_ids = mandatory_ids | set(opt_slice)
        cand_prompt = build_prompt(
            variant, tokenizer, selected_section_ids=cand_ids, render_config=cfg
        )
        if cand_prompt.token_count <= budget:
            chosen_opt = opt_slice
            chosen_prompt = cand_prompt
            break

    chosen_opt_set = set(chosen_opt)
    retained_set = mandatory_ids | chosen_opt_set
    dropped = tuple(s.section_id for s in optional if s.section_id not in chosen_opt_set)

    opt_total = sum(s.weight for s in optional)
    opt_kept = sum(s.weight for s in optional if s.section_id in chosen_opt_set)
    retention = (opt_kept / opt_total) if opt_total > 0.0 else 1.0

    return TruncationResult(
        example_id=example_id,
        language=variant.language,
        strategy="mandatory_preserving",
        budget=budget,
        original_token_count=full_prompt.token_count,
        truncated_token_count=chosen_prompt.token_count,
        was_truncated=(len(dropped) > 0),
        budget_violated=(chosen_prompt.token_count > budget),
        offset_mapping_exact=True,
        spans_unambiguous=chosen_prompt.spans_unambiguous,
        retained_section_ids=tuple(s.section_id for s in ordered if s.section_id in retained_set),
        partial_section_ids=(),
        dropped_section_ids=dropped,
        mandatory_missing_ids=(),
        section_char_coverage={
            s.section_id: (1.0 if s.section_id in retained_set else 0.0) for s in ordered
        },
        information_retention_ratio=retention,
        partial_retention_ratio=retention,
        answer_evidence_retention=_evidence_retention(evidence_section_ids, retained_set),
        empty_context_retained=(bool(optional) and len(chosen_opt) == 0),
        rendered_text=chosen_prompt.formatted_text,
        token_ids=chosen_prompt.token_ids,
        attention_mask=chosen_prompt.attention_mask,
    )


def simulate_example_truncation(
    example: AlignedExample,
    tokenizer: TokenizerAdapter,
    budget: int,
    strategy: TruncationStrategy = "right",
    *,
    languages: Sequence[str] | None = None,
    head_ratio: float = 0.5,
    render_config: RenderConfig | None = None,
) -> dict[str, TruncationResult]:
    """Run conventional truncation independently across every language of an example."""
    target_langs = list(languages) if languages is not None else sorted(example.languages.keys())
    results: dict[str, TruncationResult] = {}
    for lang in target_langs:
        if lang not in example.languages:
            raise ValueError(f"Example '{example.example_id}' missing language '{lang}'.")
        results[lang] = simulate_variant_truncation(
            example.example_id,
            example.languages[lang],
            tokenizer,
            budget,
            strategy=strategy,
            head_ratio=head_ratio,
            render_config=render_config,
            evidence_section_ids=example.evidence_section_ids,
        )
    return results


def simulate_mandatory_preserving_example(
    example: AlignedExample,
    tokenizer: TokenizerAdapter,
    budget: int,
    *,
    languages: Sequence[str] | None = None,
    render_config: RenderConfig | None = None,
) -> dict[str, TruncationResult]:
    """Run Condition C (mandatory-preserving packing) independently per language."""
    target_langs = list(languages) if languages is not None else sorted(example.languages.keys())
    results: dict[str, TruncationResult] = {}
    for lang in target_langs:
        if lang not in example.languages:
            raise ValueError(f"Example '{example.example_id}' missing language '{lang}'.")
        results[lang] = simulate_mandatory_preserving_variant(
            example.example_id,
            example.languages[lang],
            tokenizer,
            budget,
            render_config=render_config,
            evidence_section_ids=example.evidence_section_ids,
        )
    return results
