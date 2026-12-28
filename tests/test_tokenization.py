"""Tests for model-specific tokenization engine and non-additivity checks."""

from __future__ import annotations

import pytest

from contextparity.schemas import (
    AlignedExample,
    LocalizedSection,
    LocalizedVariant,
    RenderConfig,
)
from contextparity.tokenization import (
    ByteTokenizerAdapter,
    PairMergeTestTokenizer,
    build_prompt,
    load_tokenizer,
    measure_non_additivity,
    select_kept_token_indices,
)


def test_byte_tokenizer_devanagari_expansion(simple_example: AlignedExample) -> None:
    tok = ByteTokenizerAdapter()
    en_prompt = build_prompt(simple_example.languages["en"], tok)
    hi_prompt = build_prompt(simple_example.languages["hi"], tok)
    mr_prompt = build_prompt(simple_example.languages["mr"], tok)

    # Devanagari characters use 3 UTF-8 bytes vs 1 byte for ASCII.
    assert hi_prompt.token_count > en_prompt.token_count
    assert mr_prompt.token_count > en_prompt.token_count
    assert en_prompt.used_chat_template is True
    assert not tok.is_exact_model_tokenizer


def test_non_additivity_detected_from_chat_template_and_merges() -> None:
    # Boundary merge across separator ("ab") reduces full token count below sum+overhead.
    tok = PairMergeTestTokenizer(merge_pairs=["a\nb", "xy"], special_overhead=2)
    variant = LocalizedVariant(
        language="en",
        provenance="synthetic_test",
        sections=(
            LocalizedSection(section_id="s1", role="context", text="xya", order=0),
            LocalizedSection(section_id="s2", role="context", text="bxy", order=1),
        ),
    )
    cfg = RenderConfig(use_chat_template=True, section_separator="\n")
    audit = measure_non_additivity("ex_merge", variant, tok, render_config=cfg)

    assert not audit.is_additive
    assert audit.additivity_delta != 0
    assert audit.exact_full_token_count == build_prompt(variant, tok, render_config=cfg).token_count


def test_build_prompt_preserves_document_order(simple_example: AlignedExample) -> None:
    tok = ByteTokenizerAdapter()
    prompt = build_prompt(
        simple_example.languages["en"],
        tok,
        selected_section_ids={"inst", "c3", "c1", "q"},
    )
    span_ids = [s.section_id for s in prompt.section_spans]
    assert span_ids == ["inst", "c1", "c3", "q"]


def test_select_kept_token_indices_strategies() -> None:
    assert select_kept_token_indices(10, 4, "right") == [0, 1, 2, 3]
    assert select_kept_token_indices(10, 4, "left") == [6, 7, 8, 9]
    assert select_kept_token_indices(10, 4, "middle_out") == [0, 1, 8, 9]
    assert select_kept_token_indices(10, 5, "head_tail", head_ratio=0.4) == [0, 1, 7, 8, 9]
    assert select_kept_token_indices(5, 10, "right") == [0, 1, 2, 3, 4]
    assert select_kept_token_indices(5, 0, "right") == []


def test_load_tokenizer_errors_on_unknown_spec() -> None:
    with pytest.raises(ValueError, match="Unrecognized tokenizer spec"):
        load_tokenizer("invalid_spec_name")


def test_load_tokenizer_utf8_bytes() -> None:
    tok = load_tokenizer("utf8_bytes")
    assert isinstance(tok, ByteTokenizerAdapter)
