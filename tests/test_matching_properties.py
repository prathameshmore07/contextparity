"""Property-based tests for ContextParity matching invariants using Hypothesis."""

from __future__ import annotations

from itertools import combinations

from hypothesis import given, settings
from hypothesis import strategies as st

from contextparity.matching import match_context
from contextparity.schemas import AlignedExample, LocalizedSection, LocalizedVariant
from contextparity.tokenization import ByteTokenizerAdapter, build_prompt

_TOKENIZER = ByteTokenizerAdapter()


@st.composite
def aligned_multilingual_problem(draw: st.DrawFn) -> tuple[AlignedExample, int]:
    num_ctx = draw(st.integers(min_value=0, max_value=6))
    en_texts = [
        draw(st.text(alphabet="abcdefghij ", min_size=1, max_size=24)) for _ in range(num_ctx)
    ]
    # Include Devanagari characters to naturally create real token-length disparity.
    hi_texts = [
        draw(st.text(alphabet="कखगघचछजझट ", min_size=1, max_size=20)) for _ in range(num_ctx)
    ]
    weights = [float(draw(st.integers(min_value=1, max_value=5))) for _ in range(num_ctx)]

    en_secs = [LocalizedSection(section_id="inst", role="instruction", text="Rule.", order=0)]
    hi_secs = [LocalizedSection(section_id="inst", role="instruction", text="नियम", order=0)]
    for i in range(num_ctx):
        en_secs.append(
            LocalizedSection(
                section_id=f"c{i}", role="context", text=en_texts[i], weight=weights[i], order=i + 1
            )
        )
        hi_secs.append(
            LocalizedSection(
                section_id=f"c{i}", role="context", text=hi_texts[i], weight=weights[i], order=i + 1
            )
        )
    en_secs.append(LocalizedSection(section_id="q", role="query", text="Ask?", order=num_ctx + 1))
    hi_secs.append(LocalizedSection(section_id="q", role="query", text="प्र?", order=num_ctx + 1))

    ex = AlignedExample(
        example_id="prop_ex",
        languages={
            "en": LocalizedVariant(
                language="en", provenance="synthetic_test", sections=tuple(en_secs)
            ),
            "hi": LocalizedVariant(
                language="hi", provenance="synthetic_test", sections=tuple(hi_secs)
            ),
        },
    )
    budget = draw(st.integers(min_value=20, max_value=450))
    return ex, budget


@settings(max_examples=80, deadline=None)
@given(data=aligned_multilingual_problem())
def test_shared_prefix_invariants_and_exact_optimality(data: tuple[AlignedExample, int]) -> None:
    ex, budget = data
    res = match_context(ex, _TOKENIZER, budget, strategy="shared_prefix")

    en_m = build_prompt(
        ex.languages["en"], _TOKENIZER, selected_section_ids={"inst", "q"}
    ).token_count
    hi_m = build_prompt(
        ex.languages["hi"], _TOKENIZER, selected_section_ids={"inst", "q"}
    ).token_count
    mandatory_feasible = (en_m <= budget) and (hi_m <= budget)

    assert res.feasible == mandatory_feasible
    if not res.feasible:
        assert len(res.infeasible_languages) >= 1
        assert res.infeasibility_reason is not None
        return

    # Mandatory sections always preserved.
    assert "inst" in res.selected_section_ids
    assert "q" in res.selected_section_ids
    # Exact budget respected on complete formatted prompt across ALL languages.
    assert res.budget_violations == {}
    for lang in ("en", "hi"):
        actual = build_prompt(
            ex.languages[lang], _TOKENIZER, selected_section_ids=set(res.selected_section_ids)
        ).token_count
        assert actual == res.per_language_token_counts[lang]
        assert actual <= budget
    # Canonical ordering strictly preserved.
    assert res.order_preserved is True

    # Brute-force optimality check over all prefixes.
    opt_ids = [s.section_id for s in ex.languages["en"].ordered_sections() if s.role == "context"]
    max_feasible_p = 0
    for p in range(len(opt_ids) + 1):
        cand = {"inst", "q"} | set(opt_ids[:p])
        if all(
            build_prompt(ex.languages[l_], _TOKENIZER, selected_section_ids=cand).token_count
            <= budget
            for l_ in ("en", "hi")
        ):
            max_feasible_p = p
    chosen_opt = [sid for sid in res.selected_section_ids if sid in opt_ids]
    assert chosen_opt == opt_ids[:max_feasible_p]


@settings(max_examples=50, deadline=None)
@given(data=aligned_multilingual_problem())
def test_exact_subset_matches_brute_force_optimum(data: tuple[AlignedExample, int]) -> None:
    ex, budget = data
    res = match_context(ex, _TOKENIZER, budget, strategy="exact_subset")
    if not res.feasible:
        return

    assert res.optimality_proven is True
    assert res.budget_violations == {}
    assert res.order_preserved is True

    opt_secs = [s for s in ex.languages["en"].ordered_sections() if s.role == "context"]
    best_bruteforce = 0.0
    for r in range(len(opt_secs) + 1):
        for combo in combinations(opt_secs, r):
            cand_ids = {"inst", "q"} | {s.section_id for s in combo}
            if all(
                build_prompt(
                    ex.languages[l_], _TOKENIZER, selected_section_ids=cand_ids
                ).token_count
                <= budget
                for l_ in ("en", "hi")
            ):
                best_bruteforce = max(best_bruteforce, sum(s.weight for s in combo))

    assert abs(res.objective_value - best_bruteforce) < 1e-9
