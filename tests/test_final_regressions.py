"""Targeted regression tests for ContextParity v0.2.0 final validation."""

from __future__ import annotations

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from contextparity.matching import match_context
from contextparity.schemas import AlignedExample, LocalizedSection, LocalizedVariant, RenderConfig
from contextparity.tokenization import (
    ByteTokenizerAdapter,
    build_prompt,
    count_prompt_tokens,
)

_CHOICE_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def _extract_mcq(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return "INVALID"
    first = cleaned[0].upper()
    if first in ("A", "B", "C", "D") and (
        len(cleaned) == 1 or cleaned[1] in (" ", ".", ":", ")", "\n", ",", "।")
    ):
        return first
    m = _CHOICE_RE.search(cleaned)
    return m.group(1).upper() if m else "INVALID"


def test_count_prompt_tokens_matches_build_prompt_exactly(simple_example: AlignedExample) -> None:
    tok = ByteTokenizerAdapter()
    for lang in ("en", "hi", "mr"):
        var = simple_example.languages[lang]
        for subset in ({"inst", "q"}, {"inst", "c1", "q"}, None):
            fp = build_prompt(var, tok, selected_section_ids=subset)
            cnt = count_prompt_tokens(var, tok, selected_section_ids=subset)
            assert cnt == fp.token_count


def test_count_prompt_tokens_matches_real_qwen_if_cached() -> None:
    import pytest

    from contextparity.tokenization import HuggingFaceTokenizerAdapter

    try:
        tok = HuggingFaceTokenizerAdapter(
            "Qwen/Qwen2.5-0.5B-Instruct", hf_kwargs={"local_files_only": True}
        )
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B-Instruct not cached locally.")

    var = LocalizedVariant(
        language="mr",
        provenance="synthetic_test",
        sections=(
            LocalizedSection(
                section_id="inst", role="instruction", text="थोडक्यात उत्तर द्या.", order=0
            ),
            LocalizedSection(section_id="c1", role="context", text="पृथ्वी सूर्याभोवती फिरते.", order=1),
            LocalizedSection(section_id="q", role="query", text="पृथ्वी कोणाभोवती फिरते?", order=2),
        ),
    )
    for subset in ({"inst", "q"}, None):
        fp = build_prompt(var, tok, selected_section_ids=subset)
        assert count_prompt_tokens(var, tok, selected_section_ids=subset) == fp.token_count


@settings(max_examples=60, deadline=None)
@given(
    # Random non-monotonic length table over 4 optional sections (16 subsets).
    lengths=st.lists(st.integers(min_value=3, max_value=25), min_size=16, max_size=16),
    weights=st.lists(st.integers(min_value=1, max_value=5), min_size=4, max_size=4),
    budget=st.integers(min_value=4, max_value=22),
)
def test_non_monotonic_exact_subset_and_shared_prefix_vs_exhaustive(
    lengths: list[int], weights: list[int], budget: int
) -> None:
    """Property test: exact_subset, shared_prefix, and exhaustive agree on arbitrary
    non-monotonic token-length tables (no unsafe pruning or false infeasibility)."""

    class _TableTok:
        name = "table_non_mono"
        is_exact_model_tokenizer = False
        is_guaranteed_monotone = False
        supports_chat_template = False

        def render_messages(self, messages, *, add_generation_prompt=True, use_chat_template=True):  # type: ignore[no-untyped-def]
            return "".join(m.content for m in messages)

        def _mask(self, text: str) -> int:
            mask = 0
            for i in range(4):
                if f"c{i}" in text:
                    mask |= 1 << i
            return mask

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [1] * lengths[self._mask(text)]

        def encode_with_offsets(self, text: str, *, add_special_tokens: bool = False):  # type: ignore[no-untyped-def]
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return ids, [(0, 0)] * len(ids), True

        def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:  # type: ignore[no-untyped-def]
            return ""

        def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
            return len(self.encode(text, add_special_tokens=add_special_tokens))

    ex = AlignedExample(
        example_id="nm_prop",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="I", order=0),
                    *(
                        LocalizedSection(
                            section_id=f"c{i}",
                            role="context",
                            text=f"c{i}",
                            weight=float(weights[i]),
                            order=i + 1,
                        )
                        for i in range(4)
                    ),
                    LocalizedSection(section_id="q", role="query", text="Q", order=5),
                ),
            )
        },
    )
    cfg = RenderConfig(
        use_chat_template=False,
        add_generation_prompt=False,
        include_system_instructions=False,
        section_separator="",
    )
    tok = _TableTok()

    ex_res = match_context(ex, tok, budget, strategy="exhaustive", render_config=cfg)
    sp_res = match_context(ex, tok, budget, strategy="shared_prefix", render_config=cfg)
    sub_res = match_context(ex, tok, budget, strategy="exact_subset", render_config=cfg)

    # Brute-force check over all 16 subsets.
    feasible_masks = [m for m in range(16) if lengths[m] <= budget]
    if not feasible_masks:
        assert ex_res.feasible is False
        assert ex_res.infeasibility_status == "proven_infeasible"
        assert sp_res.feasible is False
        assert sp_res.infeasibility_status == "mandatory_only_overflow"
        return

    best_w = max(sum(weights[i] for i in range(4) if m & (1 << i)) for m in feasible_masks)
    assert ex_res.feasible is True
    assert ex_res.optimality_proven is True
    assert abs(ex_res.objective_value - best_w) < 1e-9

    # Whenever mandatory-only itself is feasible, exact_subset MUST match exhaustive optimum!
    if lengths[0] <= budget:
        assert sub_res.feasible is True
        assert sub_res.optimality_proven is True
        assert abs(sub_res.objective_value - best_w) < 1e-9

        # shared_prefix must match max feasible prefix mask.
        prefix_masks = [0, 1, 3, 7, 15]
        feasible_pref = [m for m in prefix_masks if lengths[m] <= budget]
        assert sp_res.feasible is True
        expected_w = max(sum(weights[i] for i in range(4) if m & (1 << i)) for m in feasible_pref)
        assert abs(sp_res.objective_value - expected_w) < 1e-9
    else:
        # Mandatory overflow on non-monotone tokenizer must NOT claim proven_infeasible!
        assert sp_res.infeasibility_status == "mandatory_only_overflow"
        assert sp_res.optimality_proven is False


def test_devanagari_combining_marks_and_repeated_spans() -> None:
    tok = ByteTokenizerAdapter()
    var = LocalizedVariant(
        language="mr",
        provenance="synthetic_test",
        sections=(
            LocalizedSection(section_id="inst", role="instruction", text="निर्देश", order=0),
            LocalizedSection(section_id="c1", role="context", text="ज्ञ क्ष त्र", order=1),
            LocalizedSection(section_id="c2", role="context", text="ज्ञ क्ष त्र", order=2),
            LocalizedSection(section_id="q", role="query", text="प्रश्न?", order=3),
        ),
    )
    fp = build_prompt(var, tok)
    assert fp.spans_unambiguous is False
    assert fp.token_count == len(fp.token_ids)
    assert len(fp.section_spans) == 4
    c_spans = [s for s in fp.section_spans if s.section_id in ("c1", "c2")]
    assert all(s.ambiguous for s in c_spans)


def test_mcq_parser_edge_cases() -> None:
    assert _extract_mcq("A") == "A"
    assert _extract_mcq("b.") == "B"
    assert _extract_mcq("C) correct") == "C"
    assert _extract_mcq("Answer: D।") == "D"
    assert _extract_mcq("") == "INVALID"
    assert _extract_mcq("Unable to determine from passage.") == "INVALID"
