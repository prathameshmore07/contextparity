"""Tests for statistical confidence intervals and paired hypothesis tests."""

from __future__ import annotations

import pytest

from contextparity.stats import (
    bootstrap_ci,
    contains_answer_score,
    exact_match_score,
    mcnemar_test,
    paired_bootstrap_diff_ci,
    paired_permutation_test,
    wilson_ci,
)


def test_wilson_ci_bounds_and_edge_cases() -> None:
    ci = wilson_ci(8, 10)
    assert ci.estimate == pytest.approx(0.8)
    assert 0.0 <= ci.lower < ci.estimate < ci.upper <= 1.0

    ci_zero = wilson_ci(0, 10)
    assert ci_zero.lower == pytest.approx(0.0)
    assert ci_zero.upper > 0.0

    ci_full = wilson_ci(10, 10)
    assert ci_full.upper == pytest.approx(1.0)
    assert ci_full.lower < 1.0

    ci_empty = wilson_ci(0, 0)
    assert ci_empty.lower == 0.0 and ci_empty.upper == 1.0


def test_bootstrap_ci_deterministic() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    a = bootstrap_ci(vals, seed=123)
    b = bootstrap_ci(vals, seed=123)
    assert a == b
    assert a.lower <= a.estimate <= a.upper


def test_paired_bootstrap_diff_ci() -> None:
    ci = paired_bootstrap_diff_ci([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], seed=42)
    assert ci.estimate == pytest.approx(1.0)
    assert ci.lower == pytest.approx(1.0)
    assert ci.upper == pytest.approx(1.0)


def test_mcnemar_exact_and_chi2() -> None:
    # Identical outcomes -> p=1.0
    same = mcnemar_test([True, False, True], [True, False, True])
    assert same.p_value == pytest.approx(1.0)

    # Strong discordant advantage -> small p
    a = [True] * 12 + [False] * 3
    b = [False] * 12 + [False] * 3
    res_exact = mcnemar_test(a, b)
    assert res_exact.test_name == "mcnemar_exact"
    assert res_exact.p_value < 0.01
    assert res_exact.effect_size == pytest.approx(0.8)

    # Large discordant count triggers chi2_cc
    a_big = [True] * 30 + [False] * 5
    b_big = [False] * 30 + [True] * 5
    res_chi2 = mcnemar_test(a_big, b_big)
    assert res_chi2.test_name == "mcnemar_chi2_cc"
    assert res_chi2.p_value < 0.001


def test_paired_permutation_test() -> None:
    res_same = paired_permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert res_same.p_value == pytest.approx(1.0)

    res_diff = paired_permutation_test([10.0] * 12, [0.0] * 12, n_permutations=2000, seed=42)
    assert res_diff.p_value < 0.01
    assert res_diff.effect_size == pytest.approx(10.0)


def test_scoring_helpers() -> None:
    assert exact_match_score("  Condensation ", "condensation") is True
    assert exact_match_score("rain", "condensation") is False
    assert exact_match_score("rain", None) is None
    assert contains_answer_score("The answer is Platform 7.", "platform 7") is True
    assert contains_answer_score("The answer is Platform 3.", "platform 7") is False
