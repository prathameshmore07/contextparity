"""Constrained cross-language context-matching algorithms with sound guarantees.

Algorithmic honesty guarantees
------------------------------
1. NEVER assumes independent per-section token counts are additive.
   Every candidate returned is verified on the COMPLETE formatted input
   (using canonical ``apply_chat_template(tokenize=True)`` for HF models).
2. Removed all unproven ``merge_saving_bound_per_section`` pruning heuristics.
3. Clearly separates ``optimality_status`` values:
   - ``"exact_proven"``: exhaustive enumeration over all feasible subsets.
   - ``"monotone_proven"``: pruned using strict monotonicity on a tokenizer with
     ``is_guaranteed_monotone=True`` (e.g., UTF-8 byte tokenizer).
   - ``"monotone_assumed"``: caller explicitly set ``assume_monotone=True`` on a
     tokenizer that is NOT guaranteed monotone (``optimality_proven=False``).
   - ``"bounded_search"``: branch-and-bound hit ``max_nodes`` without proving optimality.
   - ``"heuristic"``: ``greedy_weighted`` approximation.
   - ``"infeasible_proven"``: mandatory-only overflow on a guaranteed-monotone
     tokenizer, OR exhaustive search verified zero feasible subsets.
   - ``"mandatory_only_overflow"``: mandatory sections alone exceed budget on a
     non-monotone tokenizer (theoretical non-monotonicity not exhaustively ruled out).
4. ``optimality_proven=True`` ONLY when ``optimality_status`` is
   ``"exact_proven"``, ``"monotone_proven"``, or ``"infeasible_proven"``.
5. Matcher NEVER reads ``example.evidence_section_ids`` or ``reference_answer``.
   ``answer_evidence_retention`` is computed strictly post-hoc.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from itertools import combinations

from contextparity.dataset import get_aligned_section_order
from contextparity.schemas import (
    AlignedExample,
    FormattedPrompt,
    InfeasibilityStatus,
    LocalizedSection,
    MatchingStrategy,
    MatchResult,
    OptimalityStatus,
    RenderConfig,
    WeightPolicy,
)
from contextparity.tokenization import TokenizerAdapter, build_prompt


class _ExactVerifier:
    """Caches exact full-input formatted prompt builds and token counts."""

    def __init__(
        self,
        example: AlignedExample,
        languages: tuple[str, ...],
        tokenizer: TokenizerAdapter,
        mandatory_ids: frozenset[str],
        render_config: RenderConfig,
    ) -> None:
        self.example = example
        self.languages = languages
        self.tokenizer = tokenizer
        self.mandatory_ids = mandatory_ids
        self.render_config = render_config
        self._cache: dict[frozenset[str], dict[str, FormattedPrompt]] = {}
        self.verification_calls: int = 0

    def evaluate(self, optional_ids: frozenset[str]) -> dict[str, FormattedPrompt]:
        cached = self._cache.get(optional_ids)
        if cached is not None:
            return cached
        full_ids = set(self.mandatory_ids | optional_ids)
        prompts: dict[str, FormattedPrompt] = {}
        for lang in self.languages:
            prompts[lang] = build_prompt(
                self.example.languages[lang],
                self.tokenizer,
                selected_section_ids=full_ids,
                render_config=self.render_config,
            )
            self.verification_calls += 1
        self._cache[optional_ids] = prompts
        return prompts

    def is_feasible(
        self, optional_ids: frozenset[str], budget: int
    ) -> tuple[bool, dict[str, FormattedPrompt]]:
        prompts = self.evaluate(optional_ids)
        ok = all(p.token_count <= budget for p in prompts.values())
        return ok, prompts


def _check_order_preserved(
    canonical_sections: Sequence[LocalizedSection],
    selected_ids: set[str],
    rendered_prompts: dict[str, FormattedPrompt],
) -> bool:
    """Verify retained sections appear in canonical order in every language prompt."""
    expected = [s.section_id for s in canonical_sections if s.section_id in selected_ids]
    sys_expected = [
        s.section_id
        for s in canonical_sections
        if s.section_id in selected_ids and s.role == "instruction"
    ]
    non_sys_expected = [
        s.section_id
        for s in canonical_sections
        if s.section_id in selected_ids and s.role != "instruction"
    ]
    for prompt in rendered_prompts.values():
        span_ids = [sp.section_id for sp in prompt.section_spans]
        if span_ids != expected and span_ids != sys_expected + non_sys_expected:
            return False
    return True


def _post_hoc_evidence_retention(
    evidence_ids: Sequence[str],
    selected_all_set: set[str],
) -> float | None:
    if not evidence_ids:
        return None
    hits = sum(1 for eid in evidence_ids if eid in selected_all_set)
    return hits / len(evidence_ids)


def _build_match_result(
    *,
    example_id: str,
    evidence_section_ids: Sequence[str],
    strategy: MatchingStrategy,
    weight_policy: WeightPolicy,
    budget: int,
    languages: tuple[str, ...],
    canonical_sections: Sequence[LocalizedSection],
    mandatory_sections: Sequence[LocalizedSection],
    optional_sections: Sequence[LocalizedSection],
    selected_optional_ids: set[str],
    mandatory_prompts: dict[str, FormattedPrompt],
    final_prompts: dict[str, FormattedPrompt],
    feasible: bool,
    optimality_status: OptimalityStatus,
    infeasibility_status: InfeasibilityStatus,
    infeasibility_reason: str | None,
    infeasible_languages: tuple[str, ...],
    verification_calls: int,
    nodes_visited: int,
    t0: float,
    include_rendered_prompts: bool,
) -> MatchResult:
    mandatory_ids = tuple(s.section_id for s in mandatory_sections)
    mandatory_set = set(mandatory_ids)
    selected_all_set = mandatory_set | selected_optional_ids

    selected_ordered = tuple(
        s.section_id for s in canonical_sections if s.section_id in selected_all_set
    )
    dropped_ordered = tuple(
        s.section_id for s in optional_sections if s.section_id not in selected_optional_ids
    )

    total_opt_weight = sum(s.weight for s in optional_sections)
    obj_val = sum(s.weight for s in optional_sections if s.section_id in selected_optional_ids)
    retention = obj_val / total_opt_weight if total_opt_weight > 0.0 else (1.0 if feasible else 0.0)

    mandatory_counts = {lang: mandatory_prompts[lang].token_count for lang in languages}
    final_counts = {lang: final_prompts[lang].token_count for lang in languages}
    slack = {lang: budget - final_counts[lang] for lang in languages}
    violations = {
        lang: final_counts[lang] - budget for lang in languages if final_counts[lang] > budget
    }

    order_ok = (
        _check_order_preserved(canonical_sections, selected_all_set, final_prompts)
        if feasible
        else True
    )
    proven = optimality_status in ("exact_proven", "monotone_proven", "infeasible_proven")

    return MatchResult(
        example_id=example_id,
        strategy=strategy,
        weight_policy=weight_policy,
        budget=budget,
        languages=languages,
        feasible=feasible,
        optimality_proven=proven,
        optimality_status=optimality_status,
        infeasibility_status=infeasibility_status,
        infeasibility_reason=infeasibility_reason,
        infeasible_languages=infeasible_languages,
        mandatory_section_ids=mandatory_ids,
        selected_section_ids=selected_ordered,
        dropped_section_ids=dropped_ordered,
        empty_context_retained=(bool(optional_sections) and len(selected_optional_ids) == 0),
        per_language_mandatory_only_tokens=mandatory_counts,
        per_language_token_counts=final_counts,
        per_language_budget_slack=slack,
        objective_value=obj_val,
        total_optional_weight=total_opt_weight,
        information_retention_ratio=retention,
        answer_evidence_retention=_post_hoc_evidence_retention(
            evidence_section_ids, selected_all_set
        ),
        budget_violations=violations,
        order_preserved=order_ok,
        verification_calls=verification_calls,
        nodes_visited=nodes_visited,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        rendered_prompts=final_prompts if include_rendered_prompts else {},
    )


def _solve_shared_prefix(
    verifier: _ExactVerifier,
    optional_sections: Sequence[LocalizedSection],
    budget: int,
    *,
    assume_monotone: bool = False,
) -> tuple[set[str], dict[str, FormattedPrompt], OptimalityStatus, int]:
    """Find the maximum prefix length p* where all languages fit within ``budget``.

    When ``assume_monotone=False`` (default), scans top-down from k down to 0 so
    exact optimality holds over prefixes even under non-monotonic BPE merges.
    """
    k = len(optional_sections)
    if k == 0:
        return set(), verifier.evaluate(frozenset()), "exact_proven", 1

    if assume_monotone:
        full_set = frozenset(s.section_id for s in optional_sections)
        ok, prompts = verifier.is_feasible(full_set, budget)
        nodes = 1
        if ok:
            status: OptimalityStatus = (
                "monotone_proven"
                if verifier.tokenizer.is_guaranteed_monotone
                else "monotone_assumed"
            )
            return set(full_set), prompts, status, nodes
        lo, hi = 0, k - 1
        best_p = 0
        best_prompts = verifier.evaluate(frozenset())
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = frozenset(s.section_id for s in optional_sections[:mid])
            ok_mid, p_mid = verifier.is_feasible(cand, budget)
            nodes += 1
            if ok_mid:
                best_p = mid
                best_prompts = p_mid
                lo = mid + 1
            else:
                hi = mid - 1
        chosen = {s.section_id for s in optional_sections[:best_p]}
        status = (
            "monotone_proven" if verifier.tokenizer.is_guaranteed_monotone else "monotone_assumed"
        )
        return chosen, best_prompts, status, nodes

    nodes = 0
    for p in range(k, -1, -1):
        cand = frozenset(s.section_id for s in optional_sections[:p])
        ok, prompts = verifier.is_feasible(cand, budget)
        nodes += 1
        if ok:
            # Top-down scan checks every prefix > p and proves none is feasible.
            return set(cand), prompts, "exact_proven", nodes

    return set(), verifier.evaluate(frozenset()), "unknown", nodes


def _solve_exhaustive(
    verifier: _ExactVerifier,
    optional_sections: Sequence[LocalizedSection],
    mandatory_prompts: dict[str, FormattedPrompt],
    budget: int,
    *,
    max_subsets: int = 4096,
) -> tuple[bool, set[str], dict[str, FormattedPrompt], OptimalityStatus, int]:
    """Exhaustive 2^k correctness oracle evaluating exact full-input token counts."""
    k = len(optional_sections)
    total_subsets = 1 << k
    if total_subsets > max_subsets:
        raise ValueError(
            f"Exhaustive search over k={k} sections requires {total_subsets} subsets "
            f"(exceeds max_subsets={max_subsets})."
        )

    best_feasible = False
    best_set: set[str] = set()
    best_prompts = mandatory_prompts
    best_weight = -1.0
    nodes = 0

    for r in range(k, -1, -1):
        for combo in combinations(optional_sections, r):
            nodes += 1
            cand = frozenset(s.section_id for s in combo)
            w = sum(s.weight for s in combo)
            if best_feasible and w <= best_weight + 1e-12:
                continue
            ok, prompts = verifier.is_feasible(cand, budget)
            if ok and (not best_feasible or w > best_weight + 1e-12):
                best_feasible = True
                best_set = set(cand)
                best_prompts = prompts
                best_weight = w

    if not best_feasible:
        return False, set(), mandatory_prompts, "infeasible_proven", nodes
    return True, best_set, best_prompts, "exact_proven", nodes


def _solve_greedy_weighted(
    verifier: _ExactVerifier,
    optional_sections: Sequence[LocalizedSection],
    mandatory_prompts: dict[str, FormattedPrompt],
    budget: int,
) -> tuple[set[str], dict[str, FormattedPrompt], int]:
    """Fast heuristic: add sections in descending weight / normalized marginal cost."""
    languages = verifier.languages
    slack = {lang: max(1, budget - mandatory_prompts[lang].token_count) for lang in languages}

    scored: list[tuple[float, int, LocalizedSection]] = []
    nodes = 0
    for idx, sec in enumerate(optional_sections):
        nodes += 1
        single_prompts = verifier.evaluate(frozenset({sec.section_id}))
        if any(p.token_count > budget for p in single_prompts.values()):
            continue
        max_norm_cost = 0.0
        for lang in languages:
            delta = max(1, single_prompts[lang].token_count - mandatory_prompts[lang].token_count)
            max_norm_cost = max(max_norm_cost, delta / slack[lang])
        scored.append((sec.weight / max_norm_cost, -idx, sec))

    scored.sort(reverse=True)
    chosen: set[str] = set()
    best_prompts = mandatory_prompts
    for _, _, sec in scored:
        nodes += 1
        cand = frozenset(chosen | {sec.section_id})
        ok, prompts = verifier.is_feasible(cand, budget)
        if ok:
            chosen.add(sec.section_id)
            best_prompts = prompts
    return chosen, best_prompts, nodes


def _solve_exact_subset(
    verifier: _ExactVerifier,
    optional_sections: Sequence[LocalizedSection],
    mandatory_prompts: dict[str, FormattedPrompt],
    budget: int,
    *,
    assume_monotone: bool = False,
    exhaustive_max_sections: int = 10,
    max_nodes: int = 10_000,
) -> tuple[set[str], dict[str, FormattedPrompt], OptimalityStatus, int]:
    """Subset optimization with mathematically honest pruning and optimality status.

    Rules:
    - If ``k == 0`` or the full set fits -> ``"exact_proven"``.
    - If tokenizer is guaranteed monotone (or caller passes ``assume_monotone=True``):
      uses branch-and-bound pruning on ``token_count > budget`` (strictly valid under
      monotonicity). Status is ``"monotone_proven"`` or ``"monotone_assumed"``
      (or ``"bounded_search"`` if ``max_nodes`` is hit).
    - If tokenizer is NOT guaranteed monotone and ``assume_monotone=False``:
      - For ``k <= exhaustive_max_sections``: runs exact exhaustive search
        with ZERO unsafe pruning -> ``"exact_proven"``.
      - For ``k > exhaustive_max_sections``: runs bounded search warm-started from
        ``shared_prefix`` and ``greedy_weighted`` with NO unsafe merge-bound pruning
        -> ``"bounded_search"`` (never falsely claims ``optimality_proven=True``).
    """
    k = len(optional_sections)
    if k == 0:
        return set(), mandatory_prompts, "exact_proven", 1

    full_set = frozenset(s.section_id for s in optional_sections)
    ok_full, prompts_full = verifier.is_feasible(full_set, budget)
    if ok_full:
        return set(full_set), prompts_full, "exact_proven", 1

    can_prune_monotone = verifier.tokenizer.is_guaranteed_monotone or assume_monotone

    # Non-monotone tokenizer & tractable k -> run exact exhaustive oracle!
    if not can_prune_monotone and k <= exhaustive_max_sections:
        _, best_s, best_p, status, nodes = _solve_exhaustive(
            verifier,
            optional_sections,
            mandatory_prompts,
            budget,
            max_subsets=(1 << exhaustive_max_sections),
        )
        return best_s, best_p, status, nodes

    # Warm-start from shared_prefix (and greedy for non-monotone bounded search).
    best_set, best_prompts, _, nodes_used = _solve_shared_prefix(
        verifier, optional_sections, budget, assume_monotone=False
    )
    weight_by_id = {s.section_id: s.weight for s in optional_sections}
    best_weight = sum(weight_by_id[sid] for sid in best_set)

    if not can_prune_monotone:
        g_set, g_prompts, g_nodes = _solve_greedy_weighted(
            verifier, optional_sections, mandatory_prompts, budget
        )
        nodes_used += g_nodes
        g_weight = sum(weight_by_id[sid] for sid in g_set)
        if g_weight > best_weight + 1e-12:
            best_set, best_prompts, best_weight = g_set, g_prompts, g_weight

    languages = verifier.languages
    slack = {lang: max(1, budget - mandatory_prompts[lang].token_count) for lang in languages}

    ordered_items: list[tuple[float, LocalizedSection]] = []
    for sec in optional_sections:
        single_p = verifier.evaluate(frozenset({sec.section_id}))
        nodes_used += 1
        # Only skip single infeasible sections when monotonicity is sound/assumed.
        if can_prune_monotone and any(p.token_count > budget for p in single_p.values()):
            continue
        deltas = {
            lang: single_p[lang].token_count - mandatory_prompts[lang].token_count
            for lang in languages
        }
        max_norm = max(max(1, deltas[lang]) / slack[lang] for lang in languages)
        ordered_items.append((sec.weight / max_norm, sec))

    ordered_items.sort(key=lambda t: t[0], reverse=True)
    items = [t[1] for t in ordered_items]
    n = len(items)

    suffix_weights = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_weights[i] = suffix_weights[i + 1] + items[i].weight

    nodes_visited = nodes_used
    hit_limit = False

    def dfs(
        idx: int,
        current_set: frozenset[str],
        current_weight: float,
        current_prompts: dict[str, FormattedPrompt],
    ) -> None:
        nonlocal best_set, best_prompts, best_weight, nodes_visited, hit_limit
        if hit_limit:
            return
        nodes_visited += 1
        if nodes_visited > max_nodes:
            hit_limit = True
            return

        # Exact upper-bound prune (valid for positive weights regardless of tokenizer).
        if current_weight + suffix_weights[idx] <= best_weight + 1e-12:
            return

        if idx == n:
            if current_weight > best_weight + 1e-12 and all(
                p.token_count <= budget for p in current_prompts.values()
            ):
                best_set = set(current_set)
                best_prompts = current_prompts
                best_weight = current_weight
            return

        sec = items[idx]
        with_sec = current_set | {sec.section_id}
        ok_inc, inc_prompts = verifier.is_feasible(with_sec, budget)
        if ok_inc:
            new_weight = current_weight + sec.weight
            if new_weight > best_weight + 1e-12:
                best_set = set(with_sec)
                best_prompts = inc_prompts
                best_weight = new_weight
            dfs(idx + 1, with_sec, new_weight, inc_prompts)
        elif not can_prune_monotone:
            # Non-monotone tokenizer: do NOT prune using unproven merge bounds.
            dfs(idx + 1, with_sec, current_weight + sec.weight, inc_prompts)

        dfs(idx + 1, current_set, current_weight, current_prompts)

    dfs(0, frozenset(), 0.0, mandatory_prompts)

    if hit_limit:
        return best_set, best_prompts, "bounded_search", nodes_visited
    if verifier.tokenizer.is_guaranteed_monotone:
        return best_set, best_prompts, "monotone_proven", nodes_visited
    if assume_monotone:
        return best_set, best_prompts, "monotone_assumed", nodes_visited
    # Finished full DFS without unsafe pruning!
    return best_set, best_prompts, "exact_proven", nodes_visited


def match_context(
    example: AlignedExample,
    tokenizer: TokenizerAdapter,
    budget: int,
    *,
    strategy: MatchingStrategy = "shared_prefix",
    languages: Sequence[str] | None = None,
    render_config: RenderConfig | None = None,
    weight_policy: WeightPolicy = "error",
    assume_monotone: bool = False,
    exhaustive_max_sections: int = 10,
    max_nodes: int = 10_000,
    include_rendered_prompts: bool = True,
) -> MatchResult:
    """Solve constrained cross-language context matching for an aligned example."""
    if budget < 0:
        raise ValueError(f"Budget must be non-negative, got {budget}.")

    t0 = time.perf_counter()
    cfg = render_config or RenderConfig()
    target_langs = tuple(sorted(languages) if languages is not None else sorted(example.languages))
    canonical_sections = get_aligned_section_order(
        example, target_langs, weight_policy=weight_policy
    )

    mandatory_sections = [s for s in canonical_sections if s.required]
    optional_sections = [s for s in canonical_sections if not s.required and s.role == "context"]
    mandatory_ids = frozenset(s.section_id for s in mandatory_sections)

    verifier = _ExactVerifier(example, target_langs, tokenizer, mandatory_ids, cfg)

    # Step 0: Mandatory-only check (never silently drop mandatory sections).
    mandatory_ok, mandatory_prompts = verifier.is_feasible(frozenset(), budget)
    if not mandatory_ok:
        bad_langs = tuple(
            lang for lang in target_langs if mandatory_prompts[lang].token_count > budget
        )
        # If exhaustive strategy and k is tractable, prove whether ANY subset dips below budget.
        if (
            strategy == "exhaustive"
            and (1 << len(optional_sections)) <= (1 << exhaustive_max_sections)
            and not tokenizer.is_guaranteed_monotone
        ):
            ex_ok, ex_set, ex_prompts, ex_status, ex_nodes = _solve_exhaustive(
                verifier,
                optional_sections,
                mandatory_prompts,
                budget,
                max_subsets=(1 << exhaustive_max_sections),
            )
            if ex_ok:
                return _build_match_result(
                    example_id=example.example_id,
                    evidence_section_ids=example.evidence_section_ids,
                    strategy=strategy,
                    weight_policy=weight_policy,
                    budget=budget,
                    languages=target_langs,
                    canonical_sections=canonical_sections,
                    mandatory_sections=mandatory_sections,
                    optional_sections=optional_sections,
                    selected_optional_ids=ex_set,
                    mandatory_prompts=mandatory_prompts,
                    final_prompts=ex_prompts,
                    feasible=True,
                    optimality_status=ex_status,
                    infeasibility_status="none",
                    infeasibility_reason=None,
                    infeasible_languages=(),
                    verification_calls=verifier.verification_calls,
                    nodes_visited=ex_nodes,
                    t0=t0,
                    include_rendered_prompts=include_rendered_prompts,
                )
            inf_status: InfeasibilityStatus = "proven_infeasible"
            opt_status: OptimalityStatus = "infeasible_proven"
        elif tokenizer.is_guaranteed_monotone:
            inf_status = "proven_infeasible"
            opt_status = "infeasible_proven"
        else:
            # Non-monotone tokenizer: only mandatory-only overflow was checked.
            inf_status = "mandatory_only_overflow"
            opt_status = "mandatory_only_overflow"

        details = ", ".join(
            f"{lang}={mandatory_prompts[lang].token_count}>{budget}" for lang in bad_langs
        )
        return _build_match_result(
            example_id=example.example_id,
            evidence_section_ids=example.evidence_section_ids,
            strategy=strategy,
            weight_policy=weight_policy,
            budget=budget,
            languages=target_langs,
            canonical_sections=canonical_sections,
            mandatory_sections=mandatory_sections,
            optional_sections=optional_sections,
            selected_optional_ids=set(),
            mandatory_prompts=mandatory_prompts,
            final_prompts=mandatory_prompts,
            feasible=False,
            optimality_status=opt_status,
            infeasibility_status=inf_status,
            infeasibility_reason=(f"Mandatory sections alone exceed budget ({budget}): {details}."),
            infeasible_languages=bad_langs,
            verification_calls=verifier.verification_calls,
            nodes_visited=1,
            t0=t0,
            include_rendered_prompts=include_rendered_prompts,
        )

    if strategy == "shared_prefix":
        chosen_opt, final_prompts, opt_status, nodes = _solve_shared_prefix(
            verifier, optional_sections, budget, assume_monotone=assume_monotone
        )
    elif strategy == "exhaustive":
        _, chosen_opt, final_prompts, opt_status, nodes = _solve_exhaustive(
            verifier,
            optional_sections,
            mandatory_prompts,
            budget,
            max_subsets=(1 << exhaustive_max_sections),
        )
    elif strategy == "exact_subset":
        chosen_opt, final_prompts, opt_status, nodes = _solve_exact_subset(
            verifier,
            optional_sections,
            mandatory_prompts,
            budget,
            assume_monotone=assume_monotone,
            exhaustive_max_sections=exhaustive_max_sections,
            max_nodes=max_nodes,
        )
    elif strategy == "greedy_weighted":
        chosen_opt, final_prompts, nodes = _solve_greedy_weighted(
            verifier, optional_sections, mandatory_prompts, budget
        )
        opt_status = "heuristic"
    else:
        raise ValueError(f"Unsupported matching strategy: {strategy!r}")

    assert all(p.token_count <= budget for p in final_prompts.values()), (
        "Internal invariant violated: returned match exceeded budget."
    )

    return _build_match_result(
        example_id=example.example_id,
        evidence_section_ids=example.evidence_section_ids,
        strategy=strategy,
        weight_policy=weight_policy,
        budget=budget,
        languages=target_langs,
        canonical_sections=canonical_sections,
        mandatory_sections=mandatory_sections,
        optional_sections=optional_sections,
        selected_optional_ids=chosen_opt,
        mandatory_prompts=mandatory_prompts,
        final_prompts=final_prompts,
        feasible=True,
        optimality_status=opt_status,
        infeasibility_status="none",
        infeasibility_reason=None,
        infeasible_languages=(),
        verification_calls=verifier.verification_calls,
        nodes_visited=nodes,
        t0=t0,
        include_rendered_prompts=include_rendered_prompts,
    )
