"""Tests for upgraded v0.2 correctness, real tokenizer integration, and stats."""

from __future__ import annotations

import pytest

from contextparity.dataset import get_aligned_section_order, validate_dataset
from contextparity.discrepancy import detect_match_discrepancy, detect_truncation_discrepancy
from contextparity.matching import match_context
from contextparity.schemas import (
    AlignedExample,
    LocalizedSection,
    LocalizedVariant,
    RenderConfig,
)
from contextparity.stats import (
    clopper_pearson_ci,
    clustered_bootstrap_ci,
    gap_change_test,
    holm_bonferroni_adjust,
    wilson_ci,
)
from contextparity.tokenization import (
    ByteTokenizerAdapter,
    HuggingFaceTokenizerAdapter,
    build_prompt,
)
from contextparity.truncation import (
    simulate_example_truncation,
    simulate_mandatory_preserving_example,
)


def test_clopper_pearson_vs_wilson_and_edge_cases() -> None:
    w = wilson_ci(3, 10)
    cp = clopper_pearson_ci(3, 10)
    assert w.method == "wilson_score"
    assert cp.method == "clopper_pearson_exact"
    assert cp.lower <= w.lower < cp.estimate < w.upper <= cp.upper
    assert clopper_pearson_ci(0, 10).lower == 0.0
    assert clopper_pearson_ci(10, 10).upper == 1.0


def test_clustered_bootstrap_and_holm_adjust() -> None:
    # Two clusters with identical within-cluster values.
    vals = [1.0, 1.0, 0.0, 0.0]
    clusters = ["doc_a", "doc_a", "doc_b", "doc_b"]
    ci = clustered_bootstrap_ci(vals, clusters, seed=42)
    assert ci.estimate == pytest.approx(0.5)
    assert "clusters=2" in ci.method

    adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)
    assert holm_bonferroni_adjust([]) == []


def test_gap_change_test_detects_gap_elimination() -> None:
    ref_a = [True] * 20
    tgt_a = [False] * 20  # gap = +1.0
    ref_b = [True] * 10 + [False] * 10
    tgt_b = [True] * 10 + [False] * 10  # gap = 0.0
    res = gap_change_test(ref_a, tgt_a, ref_b, tgt_b, n_permutations=1000, seed=42)
    assert res["mean_gap_condition_a"] == pytest.approx(1.0)
    assert res["mean_gap_condition_b"] == pytest.approx(0.0)
    assert res["gap_reduction_ci"]["estimate"] == pytest.approx(1.0)
    assert res["permutation_test"]["p_value"] < 0.01


def test_weight_policy_enforcement() -> None:
    ex = AlignedExample(
        example_id="w_conflict",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="i", role="instruction", text="I", order=0),
                    LocalizedSection(
                        section_id="c1", role="context", text="A", weight=1.0, order=1
                    ),
                ),
            ),
            "hi": LocalizedVariant(
                language="hi",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="i", role="instruction", text="I", order=0),
                    LocalizedSection(
                        section_id="c1", role="context", text="A", weight=3.0, order=1
                    ),
                ),
            ),
        },
    )
    with pytest.raises(ValueError, match="Weight mismatch"):
        get_aligned_section_order(ex, weight_policy="error")

    mean_secs = get_aligned_section_order(ex, weight_policy="mean")
    assert mean_secs[1].weight == pytest.approx(2.0)

    ref_secs = get_aligned_section_order(ex, ["en", "hi"], weight_policy="reference")
    assert ref_secs[1].weight == pytest.approx(1.0)

    rep_strict = validate_dataset([ex], strict_weights=True)
    assert rep_strict.valid is False


def test_repeated_section_text_flagged_ambiguous() -> None:
    tok = ByteTokenizerAdapter()
    var = LocalizedVariant(
        language="en",
        provenance="synthetic_test",
        sections=(
            LocalizedSection(section_id="c1", role="context", text="Repeated.", order=0),
            LocalizedSection(section_id="c2", role="context", text="Repeated.", order=1),
        ),
    )
    fp = build_prompt(var, tok)
    assert fp.spans_unambiguous is False
    assert all(s.ambiguous for s in fp.section_spans)


def test_empty_matched_context_reports_none_parity_not_one(simple_example: AlignedExample) -> None:
    tok = ByteTokenizerAdapter()
    # Enough for mandatory sections in all languages, zero optional context.
    max_m = max(
        build_prompt(
            simple_example.languages[lang], tok, selected_section_ids={"inst", "q"}
        ).token_count
        for lang in ("en", "hi", "mr")
    )
    res = match_context(simple_example, tok, budget=max_m, strategy="shared_prefix")
    assert res.feasible is True
    assert res.empty_context_retained is True
    disc = detect_match_discrepancy(simple_example, res)
    assert disc.both_empty is True
    assert disc.exposure_parity_ratio is None


def test_exhaustive_oracle_handles_non_monotonic_mandatory_overflow() -> None:
    """When mandatory-only exceeds budget but adding c1 dips below, exhaustive finds it!"""

    class _DipTokenizer:
        name = "dip_test"
        is_exact_model_tokenizer = False
        is_guaranteed_monotone = False
        supports_chat_template = False

        def render_messages(self, messages, *, add_generation_prompt=True, use_chat_template=True):  # type: ignore[no-untyped-def]
            return "".join(m.content for m in messages)

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            # Mandatory only ("IQ") -> 10 tokens; adding c1 ("Ic1Q") -> 5 tokens!
            if "c1" in text:
                return [1] * 5
            return [1] * 10

        def encode_with_offsets(self, text: str, *, add_special_tokens: bool = False):  # type: ignore[no-untyped-def]
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return ids, [(0, 0)] * len(ids), True

        def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:  # type: ignore[no-untyped-def]
            return ""

        def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
            return len(self.encode(text, add_special_tokens=add_special_tokens))

    ex = AlignedExample(
        example_id="dip_ex",
        languages={
            "en": LocalizedVariant(
                language="en",
                provenance="synthetic_test",
                sections=(
                    LocalizedSection(section_id="inst", role="instruction", text="I", order=0),
                    LocalizedSection(section_id="c1", role="context", text="c1", order=1),
                    LocalizedSection(section_id="q", role="query", text="Q", order=2),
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
    tok = _DipTokenizer()

    # Non-exhaustive shared_prefix reports mandatory_only_overflow (NOT proven infeasible).
    sp = match_context(ex, tok, budget=7, strategy="shared_prefix", render_config=cfg)
    assert sp.feasible is False
    assert sp.optimality_proven is False
    assert sp.infeasibility_status == "mandatory_only_overflow"

    # Exhaustive oracle discovers that {"inst", "c1", "q"} fits in 5 <= 7!
    ex_res = match_context(ex, tok, budget=7, strategy="exhaustive", render_config=cfg)
    assert ex_res.feasible is True
    assert ex_res.optimality_proven is True
    assert ex_res.optimality_status == "exact_proven"
    assert ex_res.selected_section_ids == ("inst", "c1", "q")


def test_mandatory_preserving_condition_c(simple_example: AlignedExample) -> None:
    tok = ByteTokenizerAdapter()
    en_full = build_prompt(simple_example.languages["en"], tok).token_count
    mand_map = simulate_mandatory_preserving_example(simple_example, tok, budget=en_full)
    # English keeps everything; Hindi/Marathi protect inst & q while packing what fits.
    assert mand_map["en"].mandatory_missing_ids == ()
    assert mand_map["en"].information_retention_ratio == 1.0
    assert mand_map["hi"].mandatory_missing_ids == ()
    assert mand_map["mr"].mandatory_missing_ids == ()

    trunc_map = simulate_example_truncation(simple_example, tok, budget=en_full, strategy="right")
    d_trunc = detect_truncation_discrepancy(simple_example, trunc_map)
    assert "hi" in d_trunc.mandatory_violations


def test_real_qwen_tokenizer_canonical_ids_and_no_double_bos() -> None:
    try:
        tok = HuggingFaceTokenizerAdapter(
            "Qwen/Qwen2.5-0.5B-Instruct", hf_kwargs={"local_files_only": True}
        )
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B-Instruct tokenizer not cached locally.")

    var = LocalizedVariant(
        language="hi",
        provenance="synthetic_test",
        sections=(
            LocalizedSection(section_id="inst", role="instruction", text="संक्षेप में उत्तर दें।", order=0),
            LocalizedSection(
                section_id="c1", role="context", text="पृथ्वी सूर्य की परिक्रमा करती है।", order=1
            ),
            LocalizedSection(
                section_id="q", role="query", text="पृथ्वी किसकी परिक्रमा करती है?", order=2
            ),
        ),
    )
    fp = build_prompt(var, tok)
    assert fp.canonical_chat_template_ids is True
    assert fp.used_chat_template is True
    assert fp.token_count == len(fp.token_ids) == len(fp.attention_mask)
    assert tok.is_exact_model_tokenizer is True
    assert tok.is_guaranteed_monotone is False

    # Confirm canonical IDs match direct apply_chat_template(tokenize=True).
    direct = tok.raw_tokenizer.apply_chat_template(
        [{"role": m.role, "content": m.content} for m in fp.messages],
        tokenize=True,
        add_generation_prompt=True,
    )
    direct_ids = list(direct["input_ids"]) if hasattr(direct, "get") else list(direct)
    assert list(fp.token_ids) == direct_ids
