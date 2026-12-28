"""Tests for multilingual dataset alignment and provenance validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from contextparity.dataset import (
    filter_languages,
    get_aligned_section_order,
    load_dataset,
    save_dataset,
    validate_dataset,
)
from contextparity.schemas import AlignedExample, LocalizedSection, LocalizedVariant


def test_example_dataset_validates_cleanly(sample_examples: list[AlignedExample]) -> None:
    report = validate_dataset(sample_examples, required_languages=["en", "hi", "mr"])
    assert report.valid is True
    assert report.num_examples == len(sample_examples)
    assert report.languages_found == ("en", "hi", "mr")
    assert report.unverified_translation_count == 0


def test_mandatory_roles_forced_required() -> None:
    sec_inst = LocalizedSection(section_id="i", role="instruction", text="Do X.", required=False)
    sec_query = LocalizedSection(section_id="q", role="query", text="Why?", required=False)
    sec_des = LocalizedSection(section_id="d", role="designated", text="Keep me.", required=False)
    sec_ctx = LocalizedSection(section_id="c", role="context", text="Optional.", required=False)
    assert sec_inst.required is True
    assert sec_query.required is True
    assert sec_des.required is True
    assert sec_ctx.required is False


def test_duplicate_section_id_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate section_id"):
        LocalizedVariant(
            language="en",
            sections=(
                LocalizedSection(section_id="dup", role="context", text="a", order=0),
                LocalizedSection(section_id="dup", role="context", text="b", order=1),
            ),
        )


def test_validate_detects_misalignment_and_unverified_mt() -> None:
    bad = AlignedExample(
        example_id="bad_1",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="human_verified",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="Inst.", order=0),
                    LocalizedSection(section_id="c1", role="context", text="A", order=1),
                ),
            ),
            "hi": LocalizedVariant(
                language="hi",
                provenance="unverified_mt",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="निर्देश", order=0),
                ),
            ),
        },
    )
    rep_warn = validate_dataset([bad], strict_provenance=False)
    assert rep_warn.valid is False
    assert rep_warn.unverified_translation_count == 1
    assert "bad_1" in rep_warn.misaligned_example_ids

    rep_strict = validate_dataset([bad], strict_provenance=True)
    assert any("unverified_mt" in e for e in rep_strict.errors)

    with pytest.raises(ValueError, match="Section alignment mismatch"):
        get_aligned_section_order(bad)


def test_roundtrip_save_and_filter(sample_examples: list[AlignedExample], tmp_path: Path) -> None:
    subset = filter_languages(sample_examples, ["en", "hi"])
    out = save_dataset(subset, tmp_path / "subset.jsonl")
    reloaded = load_dataset(out)
    assert len(reloaded) == len(subset)
    assert all(set(ex.languages.keys()) == {"en", "hi"} for ex in reloaded)
