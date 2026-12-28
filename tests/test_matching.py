"""Tests for constrained context-matching algorithms and infeasibility detection."""

from __future__ import annotations

from contextparity.discrepancy import detect_match_discrepancy
from contextparity.matching import match_context
from contextparity.schemas import AlignedExample, LocalizedSection, LocalizedVariant, RenderConfig
from contextparity.tokenization import ByteTokenizerAdapter, build_prompt


def test_shared_prefix_matches_all_languages_and_respects_budget(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    # Compute mandatory-only cost for Marathi (longest byte representation) + room for c1 only.
    mr_m = build_prompt(
        simple_example.languages["mr"], byte_tokenizer, selected_section_ids={"inst", "q"}
    ).token_count
    mr_m_c1 = build_prompt(
        simple_example.languages["mr"], byte_tokenizer, selected_section_ids={"inst", "c1", "q"}
    ).token_count
    mr_m_c1_c2 = build_prompt(
        simple_example.languages["mr"],
        byte_tokenizer,
        selected_section_ids={"inst", "c1", "c2", "q"},
    ).token_count
    assert mr_m < mr_m_c1 < mr_m_c1_c2

    budget = mr_m_c1 + 2
    res = match_context(simple_example, byte_tokenizer, budget, strategy="shared_prefix")
    assert res.feasible is True
    assert res.optimality_proven is True
    assert res.order_preserved is True
    assert res.budget_violations == {}
    assert set(res.selected_section_ids) == {"inst", "c1", "q"}
    assert res.selected_section_ids == ("inst", "c1", "q")
    assert all(c <= budget for c in res.per_language_token_counts.values())

    disc = detect_match_discrepancy(simple_example, res)
    assert disc.is_consistent is True
    assert disc.retention_gap == 0.0
    assert disc.exposure_parity_ratio == 1.0


def test_infeasible_detected_when_mandatory_exceeds_budget(
    simple_example: AlignedExample, byte_tokenizer: ByteTokenizerAdapter
) -> None:
    en_m = build_prompt(
        simple_example.languages["en"], byte_tokenizer, selected_section_ids={"inst", "q"}
    ).token_count
    # Budget fits English mandatory sections, NOT Hindi/Marathi mandatory sections!
    res = match_context(simple_example, byte_tokenizer, budget=en_m, strategy="shared_prefix")
    assert res.feasible is False
    assert "hi" in res.infeasible_languages
    assert "mr" in res.infeasible_languages
    assert "en" not in res.infeasible_languages
    assert res.infeasibility_reason is not None
    assert "Mandatory sections alone exceed budget" in res.infeasibility_reason

    disc = detect_match_discrepancy(simple_example, res)
    assert disc.is_consistent is False
    assert "hi" in disc.mandatory_violations


def test_exact_subset_outperforms_shared_prefix_when_first_section_is_huge(
    byte_tokenizer: ByteTokenizerAdapter,
) -> None:
    ex = AlignedExample(
        example_id="huge_first",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="Rules.", order=0),
                    LocalizedSection(
                        section_id="c1", role="context", text="X" * 300, order=1, weight=1.0
                    ),
                    LocalizedSection(
                        section_id="c2", role="context", text="Small two.", order=2, weight=1.0
                    ),
                    LocalizedSection(
                        section_id="c3", role="context", text="Small three.", order=3, weight=1.0
                    ),
                    LocalizedSection(section_id="q", role="query", text="Q?", order=4),
                ),
            ),
            "hi": LocalizedVariant(
                language="hi",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="नियम।", order=0),
                    LocalizedSection(
                        section_id="c1", role="context", text="अ" * 120, order=1, weight=1.0
                    ),
                    LocalizedSection(
                        section_id="c2", role="context", text="दो।", order=2, weight=1.0
                    ),
                    LocalizedSection(
                        section_id="c3", role="context", text="तीन।", order=3, weight=1.0
                    ),
                    LocalizedSection(section_id="q", role="query", text="प्र?", order=4),
                ),
            ),
        },
    )
    budget = 160
    prefix_res = match_context(ex, byte_tokenizer, budget, strategy="shared_prefix")
    subset_res = match_context(ex, byte_tokenizer, budget, strategy="exact_subset")
    greedy_res = match_context(ex, byte_tokenizer, budget, strategy="greedy_weighted")

    # c1 blocks shared_prefix entirely (0 optional sections kept)!
    assert prefix_res.selected_section_ids == ("inst", "q")
    assert prefix_res.objective_value == 0.0

    # exact_subset recovers {c2, c3} in original document order!
    assert subset_res.selected_section_ids == ("inst", "c2", "c3", "q")
    assert subset_res.objective_value == 2.0
    assert subset_res.optimality_proven is True
    assert subset_res.order_preserved is True
    assert subset_res.budget_violations == {}

    # greedy also finds {c2, c3} here.
    assert greedy_res.objective_value == 2.0
    assert greedy_res.order_preserved is True


def test_shared_prefix_exact_under_non_monotonic_pair_merge() -> None:
    # Adding c2 merges across boundary with c1 ("AB") and with trailing "Q" ("CDQ")?
    # Better: use a custom non-monotonic test tokenizer that merges the exact full-string
    # transition to rigorously prove top-down scan beats monotone binary search.
    class _NonMonoTokenizer:
        name = "non_mono_test"
        is_exact_model_tokenizer = False
        is_guaranteed_monotone = False
        supports_chat_template = False

        def render_messages(self, messages, *, add_generation_prompt=True, use_chat_template=True):  # type: ignore[no-untyped-def]
            return "".join(m.content for m in messages)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            # Explicitly non-monotonic: p=0 -> 4, p=1 -> 10, p=2 -> 6, p=3 -> 20.
            if "c3" in text:
                return [1] * 20
            if "c1c2" in text:
                return [1] * 6
            if "c1" in text:
                return [1] * 10
            return [1] * 4

        def encode_with_offsets(self, text: str, *, add_special_tokens: bool = False):  # type: ignore[no-untyped-def]
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return ids, [(0, 0)] * len(ids), True

        def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:  # type: ignore[no-untyped-def]
            return ""

        def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
            return len(self.encode(text, add_special_tokens=add_special_tokens))

    tok = _NonMonoTokenizer()
    ex = AlignedExample(
        example_id="non_mono",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="I", order=0),
                    LocalizedSection(section_id="c1", role="context", text="c1", order=1),
                    LocalizedSection(section_id="c2", role="context", text="c2", order=2),
                    LocalizedSection(section_id="c3", role="context", text="c3", order=3),
                    LocalizedSection(section_id="q", role="query", text="Q", order=4),
                ),
            ),
        },
    )
    cfg = RenderConfig(
        use_chat_template=False,
        add_generation_prompt=False,
        include_system_instructions=False,
        section_separator="",
    )
    p0 = build_prompt(
        ex.languages["en"], tok, selected_section_ids={"inst", "q"}, render_config=cfg
    ).token_count
    p1 = build_prompt(
        ex.languages["en"], tok, selected_section_ids={"inst", "c1", "q"}, render_config=cfg
    ).token_count
    p2 = build_prompt(
        ex.languages["en"], tok, selected_section_ids={"inst", "c1", "c2", "q"}, render_config=cfg
    ).token_count
    p3 = build_prompt(
        ex.languages["en"],
        tok,
        selected_section_ids={"inst", "c1", "c2", "c3", "q"},
        render_config=cfg,
    ).token_count
    assert (p0, p1, p2, p3) == (4, 10, 6, 20)

    # Budget=7: p=0 fits (4<=7), p=1 FAILS (10>7), p=2 FITS (6<=7), p=3 FAILS (20>7)!
    res_exact = match_context(
        ex, tok, budget=7, strategy="shared_prefix", assume_monotone=False, render_config=cfg
    )
    assert res_exact.feasible is True
    assert res_exact.selected_section_ids == ("inst", "c1", "c2", "q")
    assert res_exact.per_language_token_counts["en"] == 6

    # Verify binary search (assume_monotone=True) misses p=2 because mid=1 fails!
    res_bsearch = match_context(
        ex, tok, budget=7, strategy="shared_prefix", assume_monotone=True, render_config=cfg
    )
    assert res_bsearch.selected_section_ids == ("inst", "q")
