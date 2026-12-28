"""Statistical analysis utilities for paired multilingual LLM evaluations.

Statistical accuracy notes:
- ``wilson_ci`` is a score-based asymptotic confidence interval for a binomial
  proportion (NOT an exact binomial interval).
- ``clopper_pearson_ci`` is the true exact binomial confidence interval via the
  Beta distribution.
- ``clustered_bootstrap_ci`` and ``clustered_paired_diff_ci`` resample at the
  document/cluster level so multiple questions sharing a passage are not treated
  as independent observations.
- ``holm_bonferroni_adjust`` provides step-down FWER control for multiple tests.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from contextparity.schemas import ConfidenceInterval, PairedTestResult


def wilson_ci(
    successes: int,
    n: int,
    *,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute the Wilson score confidence interval (asymptotic, NOT exact binomial)."""
    if n < 0:
        raise ValueError(f"Sample size n must be non-negative, got {n}.")
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}].")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    if n == 0:
        return ConfidenceInterval(
            estimate=0.0,
            lower=0.0,
            upper=1.0,
            confidence_level=confidence_level,
            method="wilson_score",
        )

    p_hat = successes / n
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return ConfidenceInterval(
        estimate=p_hat,
        lower=max(0.0, center - margin),
        upper=min(1.0, center + margin),
        confidence_level=confidence_level,
        method="wilson_score",
    )


def clopper_pearson_ci(
    successes: int,
    n: int,
    *,
    confidence_level: float = 0.95,
) -> ConfidenceInterval:
    """Compute the exact binomial (Clopper-Pearson) confidence interval."""
    if n < 0:
        raise ValueError(f"Sample size n must be non-negative, got {n}.")
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}].")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    if n == 0:
        return ConfidenceInterval(
            estimate=0.0,
            lower=0.0,
            upper=1.0,
            confidence_level=confidence_level,
            method="clopper_pearson_exact",
        )

    alpha = 1.0 - confidence_level
    lower = (
        0.0 if successes == 0 else float(stats.beta.ppf(alpha / 2.0, successes, n - successes + 1))
    )
    upper = (
        1.0
        if successes == n
        else float(stats.beta.ppf(1.0 - alpha / 2.0, successes + 1, n - successes))
    )
    return ConfidenceInterval(
        estimate=successes / n,
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        method="clopper_pearson_exact",
    )


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat_fn: Callable[[NDArray[np.float64]], float] | None = None,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty input.")
    if n_resamples < 100:
        raise ValueError(f"n_resamples should be >= 100, got {n_resamples}.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    fn = stat_fn if stat_fn is not None else lambda x: float(np.mean(x))
    point = float(fn(arr))
    rng = np.random.default_rng(seed)
    n = arr.size
    boot = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot[i] = fn(sample)
    alpha = 1.0 - confidence_level
    return ConfidenceInterval(
        estimate=point,
        lower=float(np.quantile(boot, alpha / 2.0)),
        upper=float(np.quantile(boot, 1.0 - alpha / 2.0)),
        confidence_level=confidence_level,
        method=f"bootstrap_percentile(n={n_resamples})",
    )


def clustered_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Document/cluster-level percentile bootstrap CI for the sample mean."""
    if len(values) != len(cluster_ids):
        raise ValueError(
            f"values ({len(values)}) and cluster_ids ({len(cluster_ids)}) length mismatch."
        )
    if not values:
        raise ValueError("Cannot compute clustered bootstrap CI on empty input.")

    clusters: dict[str, list[float]] = defaultdict(list)
    for v, cid in zip(values, cluster_ids, strict=True):
        clusters[cid].append(float(v))
    keys = sorted(clusters.keys())
    c_sums = np.array([sum(clusters[k]) for k in keys], dtype=float)
    c_cnts = np.array([len(clusters[k]) for k in keys], dtype=float)
    n_clusters = len(keys)

    point = float(np.sum(c_sums) / np.sum(c_cnts))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        boot[i] = float(np.sum(c_sums[idx]) / np.sum(c_cnts[idx]))

    alpha = 1.0 - confidence_level
    return ConfidenceInterval(
        estimate=point,
        lower=float(np.quantile(boot, alpha / 2.0)),
        upper=float(np.quantile(boot, 1.0 - alpha / 2.0)),
        confidence_level=confidence_level,
        method=f"clustered_bootstrap(clusters={n_clusters},n={n_resamples})",
    )


def paired_bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a paired (optionally clustered) bootstrap CI for mean(a - b)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}.")
    diffs = (arr_a - arr_b).tolist()
    if cluster_ids is not None:
        return clustered_bootstrap_ci(
            diffs,
            cluster_ids,
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
    return bootstrap_ci(
        diffs, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
    )


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    *,
    exact_threshold: int = 25,
) -> PairedTestResult:
    """Paired McNemar's test comparing two binary outcome sequences."""
    if len(correct_a) != len(correct_b):
        raise ValueError(
            f"Paired sequences must have equal length: {len(correct_a)} vs {len(correct_b)}."
        )
    n = len(correct_a)
    n10 = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a and not b)
    n01 = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if not a and b)
    discordant = n10 + n01
    risk_diff = (sum(correct_a) - sum(correct_b)) / n if n > 0 else 0.0

    if discordant == 0:
        return PairedTestResult(
            test_name="mcnemar_exact",
            n_pairs=n,
            statistic=0.0,
            p_value=1.0,
            effect_size=risk_diff,
            notes="No discordant pairs (n10=0, n01=0).",
        )

    if discordant < exact_threshold:
        res = stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided")
        return PairedTestResult(
            test_name="mcnemar_exact",
            n_pairs=n,
            statistic=float(min(n10, n01)),
            p_value=float(res.pvalue),
            effect_size=risk_diff,
            notes=f"Exact binomial test on discordant pairs (n10={n10}, n01={n01}).",
        )

    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / discordant
    p_val = float(stats.chi2.sf(chi2, df=1))
    return PairedTestResult(
        test_name="mcnemar_chi2_cc",
        n_pairs=n,
        statistic=float(chi2),
        p_value=p_val,
        effect_size=risk_diff,
        notes=f"Continuity-corrected chi2 test (n10={n10}, n01={n01}).",
    )


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> PairedTestResult:
    """Two-sided paired sign-flip permutation test on mean(a - b)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}.")
    n = arr_a.size
    if n == 0:
        return PairedTestResult(
            test_name="paired_permutation",
            n_pairs=0,
            statistic=0.0,
            p_value=1.0,
            effect_size=0.0,
            notes="Empty input.",
        )

    diffs = arr_a - arr_b
    observed = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return PairedTestResult(
            test_name="paired_permutation",
            n_pairs=n,
            statistic=0.0,
            p_value=1.0,
            effect_size=0.0,
            notes="All paired differences are zero.",
        )

    rng = np.random.default_rng(seed)
    abs_obs = abs(observed)
    extreme = 0
    for _ in range(n_permutations):
        signs = rng.choice((-1.0, 1.0), size=n)
        if abs(float(np.mean(diffs * signs))) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_permutations + 1)
    return PairedTestResult(
        test_name="paired_permutation",
        n_pairs=n,
        statistic=observed,
        p_value=float(p_val),
        effect_size=observed,
        notes=f"Two-sided sign-flip test with n_permutations={n_permutations}.",
    )


def gap_change_test(
    ref_a: Sequence[bool],
    tgt_a: Sequence[bool],
    ref_b: Sequence[bool],
    tgt_b: Sequence[bool],
    *,
    cluster_ids: Sequence[str] | None = None,
    n_resamples: int = 2000,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Directly test whether the cross-language gap changes between condition A and B.

    Defines per-example gap under condition c as:
        g_c(i) = 1[ref_c(i)] - 1[tgt_c(i)]
    and evaluates delta(i) = g_A(i) - g_B(i). Positive delta means condition B
    has a smaller (ref - tgt) gap than condition A.
    """
    n = len(ref_a)
    if not (len(tgt_a) == len(ref_b) == len(tgt_b) == n):
        raise ValueError("All four outcome sequences must have identical length.")
    gap_a = [float(int(r) - int(t)) for r, t in zip(ref_a, tgt_a, strict=True)]
    gap_b = [float(int(r) - int(t)) for r, t in zip(ref_b, tgt_b, strict=True)]

    ci = paired_bootstrap_diff_ci(
        gap_a,
        gap_b,
        cluster_ids=cluster_ids,
        n_resamples=n_resamples,
        seed=seed,
    )
    perm = paired_permutation_test(gap_a, gap_b, n_permutations=n_permutations, seed=seed)
    return {
        "n_pairs": n,
        "mean_gap_condition_a": float(np.mean(gap_a)) if n > 0 else 0.0,
        "mean_gap_condition_b": float(np.mean(gap_b)) if n > 0 else 0.0,
        "gap_reduction_ci": ci.model_dump(),
        "permutation_test": perm.model_dump(),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down FWER adjustment to a sequence of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def exact_match_score(prediction: str, reference: str | None) -> bool | None:
    """Case- and whitespace-normalized exact match (returns None if no reference)."""
    if reference is None:
        return None
    norm_pred = " ".join(prediction.strip().lower().split())
    norm_ref = " ".join(reference.strip().lower().split())
    return norm_pred == norm_ref


def contains_answer_score(prediction: str, reference: str | None) -> bool | None:
    """Case- and whitespace-normalized substring match (returns None if no reference)."""
    if reference is None:
        return None
    norm_pred = " ".join(prediction.strip().lower().split())
    norm_ref = " ".join(reference.strip().lower().split())
    return norm_ref in norm_pred if norm_ref else (norm_pred == "")


def summarize_paired_conditions(
    records_by_key: dict[tuple[str, str, str], dict[str, Any]],
    *,
    languages: Sequence[str],
    conditions: Sequence[str],
    reference_language: str = "en",
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-(condition, language) metrics, CIs, gaps, gap-change & Holm tests.

    Reports ALL-sample metrics and MATCHED-sample (feasible across all evaluated
    conditions) metrics separately.
    """
    all_example_ids = sorted({eid for (_, _, eid) in records_by_key})

    # Identify examples feasible across every condition and language.
    feasible_matched_ids = [
        eid
        for eid in all_example_ids
        if all(
            (cond, lang, eid) in records_by_key
            and not records_by_key[(cond, lang, eid)].get("infeasible", False)
            for cond in conditions
            for lang in languages
        )
    ]

    def _subset_summary(example_ids: list[str]) -> dict[str, Any]:
        id_set = set(example_ids)
        out: dict[str, Any] = {
            "num_examples": len(example_ids),
            "by_condition": {},
            "language_gaps": {},
            "gap_change_tests": {},
            "paired_accuracy_tests": {},
        }
        for cond in conditions:
            cond_block: dict[str, Any] = {}
            for lang in languages:
                rows = [
                    v
                    for (c, l_, eid), v in records_by_key.items()
                    if c == cond and l_ == lang and eid in id_set
                ]
                if not rows:
                    continue
                scored = [r["correct"] for r in rows if r["correct"] is not None]
                k_ok = sum(bool(x) for x in scored)
                acc_wilson = wilson_ci(k_ok, len(scored)).model_dump() if scored else None
                acc_exact = clopper_pearson_ci(k_ok, len(scored)).model_dump() if scored else None
                retentions = [float(r["information_retention_ratio"]) for r in rows]
                clusters = [str(r.get("document_id") or r["example_id"]) for r in rows]
                ev_vals = [
                    float(r["answer_evidence_retention"])
                    for r in rows
                    if r.get("answer_evidence_retention") is not None
                ]
                cond_block[lang] = {
                    "n": len(rows),
                    "n_scored": len(scored),
                    "accuracy_wilson_ci": acc_wilson,
                    "accuracy_exact_binomial_ci": acc_exact,
                    "retention_clustered_ci": (
                        clustered_bootstrap_ci(retentions, clusters, seed=seed).model_dump()
                        if retentions
                        else None
                    ),
                    "mean_partial_retention": float(
                        np.mean([float(r.get("partial_retention_ratio", 1.0)) for r in rows])
                    ),
                    "mean_evidence_retention": float(np.mean(ev_vals)) if ev_vals else None,
                    "empty_context_count": sum(
                        1 for r in rows if r.get("empty_context_retained", False)
                    ),
                    "mean_tokens": float(np.mean([r["prompt_token_count"] for r in rows])),
                    "budget_violations": sum(1 for r in rows if r["budget_violated"]),
                    "context_limit_exceeded": sum(
                        1 for r in rows if r.get("context_limit_exceeded", False)
                    ),
                    "mandatory_violations": sum(1 for r in rows if not r["mandatory_preserved"]),
                    "infeasible_count": sum(1 for r in rows if r.get("infeasible", False)),
                }
            out["by_condition"][cond] = cond_block

            if reference_language in cond_block:
                gaps: dict[str, Any] = {}
                for lang in languages:
                    if lang == reference_language or lang not in cond_block:
                        continue
                    common_ids = [
                        eid
                        for eid in example_ids
                        if (cond, reference_language, eid) in records_by_key
                        and (cond, lang, eid) in records_by_key
                        and records_by_key[(cond, reference_language, eid)]["correct"] is not None
                        and records_by_key[(cond, lang, eid)]["correct"] is not None
                    ]
                    if not common_ids:
                        continue
                    ref_vals = [
                        float(bool(records_by_key[(cond, reference_language, e)]["correct"]))
                        for e in common_ids
                    ]
                    tgt_vals = [
                        float(bool(records_by_key[(cond, lang, e)]["correct"])) for e in common_ids
                    ]
                    c_ids = [
                        str(records_by_key[(cond, reference_language, e)].get("document_id") or e)
                        for e in common_ids
                    ]
                    gaps[f"{reference_language}-{lang}"] = paired_bootstrap_diff_ci(
                        ref_vals, tgt_vals, cluster_ids=c_ids, seed=seed
                    ).model_dump()
                out["language_gaps"][cond] = gaps

        # Paired accuracy tests & direct gap-change tests comparing matched vs baselines.
        raw_acc_tests: list[tuple[str, PairedTestResult]] = []
        raw_gap_keys: list[str] = []
        raw_gap_pvals: list[float] = []

        if "matched_context" in conditions:
            for base in ("conventional_truncation", "mandatory_preserving_truncation"):
                if base not in conditions:
                    continue
                for lang in languages:
                    common = [
                        eid
                        for eid in example_ids
                        if (base, lang, eid) in records_by_key
                        and ("matched_context", lang, eid) in records_by_key
                        and records_by_key[(base, lang, eid)]["correct"] is not None
                        and records_by_key[("matched_context", lang, eid)]["correct"] is not None
                    ]
                    if common:
                        m_c = [
                            bool(records_by_key[("matched_context", lang, e)]["correct"])
                            for e in common
                        ]
                        b_c = [bool(records_by_key[(base, lang, e)]["correct"]) for e in common]
                        key = f"{lang}:matched_vs_{base}"
                        raw_acc_tests.append((key, mcnemar_test(m_c, b_c)))

                    if lang == reference_language or reference_language not in languages:
                        continue
                    g_common = [
                        eid
                        for eid in example_ids
                        if all(
                            (c, l_, eid) in records_by_key
                            and records_by_key[(c, l_, eid)]["correct"] is not None
                            for c in (base, "matched_context")
                            for l_ in (reference_language, lang)
                        )
                    ]
                    if g_common:
                        ref_base = [
                            bool(records_by_key[(base, reference_language, e)]["correct"])
                            for e in g_common
                        ]
                        tgt_base = [
                            bool(records_by_key[(base, lang, e)]["correct"]) for e in g_common
                        ]
                        ref_m = [
                            bool(
                                records_by_key[("matched_context", reference_language, e)][
                                    "correct"
                                ]
                            )
                            for e in g_common
                        ]
                        tgt_m = [
                            bool(records_by_key[("matched_context", lang, e)]["correct"])
                            for e in g_common
                        ]
                        c_ids = [
                            str(
                                records_by_key[(base, reference_language, e)].get("document_id")
                                or e
                            )
                            for e in g_common
                        ]
                        g_res = gap_change_test(
                            ref_base, tgt_base, ref_m, tgt_m, cluster_ids=c_ids, seed=seed
                        )
                        g_key = f"{reference_language}-{lang}:{base}_to_matched"
                        out["gap_change_tests"][g_key] = g_res
                        raw_gap_keys.append(g_key)
                        raw_gap_pvals.append(float(g_res["permutation_test"]["p_value"]))

        if raw_acc_tests:
            adj = holm_bonferroni_adjust([t.p_value for _, t in raw_acc_tests])
            for (key, t), adj_p in zip(raw_acc_tests, adj, strict=True):
                out["paired_accuracy_tests"][key] = t.model_copy(
                    update={"adjusted_p_value": adj_p}
                ).model_dump()

        if raw_gap_keys:
            adj_g = holm_bonferroni_adjust(raw_gap_pvals)
            for key, adj_p in zip(raw_gap_keys, adj_g, strict=True):
                out["gap_change_tests"][key]["permutation_test"]["adjusted_p_value"] = adj_p

        return out

    return {
        "all_samples": _subset_summary(all_example_ids),
        "matched_feasible_samples": _subset_summary(feasible_matched_ids),
        "infeasible_excluded_count": len(all_example_ids) - len(feasible_matched_ids),
    }
