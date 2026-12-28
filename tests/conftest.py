"""Shared test fixtures for ContextParity."""

from __future__ import annotations

from pathlib import Path

import pytest

from contextparity.dataset import load_dataset
from contextparity.schemas import AlignedExample, LocalizedSection, LocalizedVariant
from contextparity.tokenization import ByteTokenizerAdapter

EXAMPLES_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "examples" / "aligned_en_hi_mr.jsonl"
)


@pytest.fixture
def byte_tokenizer() -> ByteTokenizerAdapter:
    return ByteTokenizerAdapter()


@pytest.fixture
def sample_examples() -> list[AlignedExample]:
    return load_dataset(EXAMPLES_PATH)


@pytest.fixture
def simple_example() -> AlignedExample:
    return AlignedExample(
        example_id="simple_1",
        domain="test",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                reference_answer="alpha",
                sections=(
                    LocalizedSection(
                        section_id="inst", role="instruction", text="Answer briefly.", order=0
                    ),
                    LocalizedSection(
                        section_id="c1",
                        role="context",
                        text="Fact one is alpha.",
                        order=1,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c2",
                        role="context",
                        text="Fact two is beta.",
                        order=2,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c3",
                        role="context",
                        text="Fact three is gamma.",
                        order=3,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="q", role="query", text="What is fact one?", order=4
                    ),
                ),
            ),
            "hi": LocalizedVariant(
                language="hi",
                provenance="synthetic_test",
                reference_answer="अल्फ़ा",
                sections=(
                    LocalizedSection(
                        section_id="inst", role="instruction", text="संक्षेप में उत्तर दें।", order=0
                    ),
                    LocalizedSection(
                        section_id="c1",
                        role="context",
                        text="पहला तथ्य अल्फ़ा है।",
                        order=1,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c2",
                        role="context",
                        text="दूसरा तथ्य बीटा है।",
                        order=2,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c3",
                        role="context",
                        text="तीसरा तथ्य गामा है।",
                        order=3,
                        weight=1.0,
                    ),
                    LocalizedSection(section_id="q", role="query", text="पहला तथ्य क्या है?", order=4),
                ),
            ),
            "mr": LocalizedVariant(
                language="mr",
                provenance="synthetic_test",
                reference_answer="अल्फा",
                sections=(
                    LocalizedSection(
                        section_id="inst", role="instruction", text="थोडक्यात उत्तर द्या.", order=0
                    ),
                    LocalizedSection(
                        section_id="c1",
                        role="context",
                        text="पहिले तथ्य अल्फा आहे.",
                        order=1,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c2",
                        role="context",
                        text="दुसरे तथ्य बीटा आहे.",
                        order=2,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="c3",
                        role="context",
                        text="तिसरे तथ्य गामा आहे.",
                        order=3,
                        weight=1.0,
                    ),
                    LocalizedSection(
                        section_id="q", role="query", text="पहिले तथ्य काय आहे?", order=4
                    ),
                ),
            ),
        },
    )
