"""Tests for conventional truncation simulation and cross-language discrepancy detection."""

from __future__ import annotations

from contextparity.discrepancy import detect_truncation_discrepancy, summarize_discrepancies
from contextparity.schemas import AlignedExample
from contextparity.tokenization import ByteTokenizerAdapter, build_prompt
from contextparity.truncation import simulate_example_truncation, simulate_variant_truncation


def test_right_truncation_causes_cross_language_asymmetry(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    en_full = build_prompt(simple_example.languages["en"], byte_tokenizer).token_count
    hi_full = build_prompt(simple_example.languages["hi"], byte_tokenizer).token_count
    assert en_full < hi_full

    # Budget fits ALL of English, but cuts off Hindi/Marathi context & query!
    budget = en_full
    trunc_map = simulate_example_truncation(
        simple_example, byte_tokenizer, budget, strategy="right"
    )
    rep = detect_truncation_discrepancy(simple_example, trunc_map)

    assert trunc_map["en"].was_truncated is False
    assert trunc_map["en"].information_retention_ratio == 1.0
    assert trunc_map["hi"].was_truncated is True
    assert trunc_map["hi"].information_retention_ratio < 1.0
    assert "q" in trunc_map["hi"].mandatory_missing_ids

    assert rep.is_consistent is False
    assert rep.retention_gap > 0.0
    assert rep.exposure_parity_ratio < 1.0
    assert "hi" in rep.mandatory_violations
    assert rep.budget_violations == {}


def test_multibyte_devanagari_mid_character_cut_marked_partial(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    # Find a budget that lands strictly inside a 3-byte Devanagari character of c1.
    full = build_prompt(simple_example.languages["hi"], byte_tokenizer)
    c1_span = next(s for s in full.section_spans if s.section_id == "c1")
    prefix_bytes = len(full.formatted_text[: c1_span.char_start].encode("utf-8")) + 1  # BOS
    # Cut 2 bytes into c1 (inside first 3-byte Devanagari codepoint).
    res = simulate_variant_truncation(
        simple_example.example_id,
        simple_example.languages["hi"],
        byte_tokenizer,
        budget=prefix_bytes + 2,
        strategy="right",
    )
    assert "c1" not in res.retained_section_ids
    assert res.section_char_coverage["c1"] == 0.0


def test_left_truncation_drops_instructions(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    hi_full = build_prompt(simple_example.languages["hi"], byte_tokenizer).token_count
    res = simulate_variant_truncation(
        simple_example.example_id,
        simple_example.languages["hi"],
        byte_tokenizer,
        budget=hi_full - 40,
        strategy="left",
    )
    assert "inst" in res.mandatory_missing_ids
    assert res.truncated_token_count <= hi_full - 40


def test_summarize_discrepancies_empty() -> None:
    summary = summarize_discrepancies([])
    assert summary["num_examples"] == 0
    assert summary["consistent_rate"] == 0.0
