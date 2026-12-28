# Methodology & Limitations

## Research Hypothesis

> **H₁ (falsifiable):** Language-dependent context truncation contributes to measured multilingual performance disparities in some fixed-budget LLM evaluation tasks.

ContextParity is designed to *test* this hypothesis empirically — including returning negative or null results when matching does not change gaps or reduces overall accuracy.

## Experimental Conditions

Every evaluation compares four paired conditions on the exact same aligned examples:

1. **A. `full_context`**: No budget constraint. Baseline multilingual comprehension reference.
2. **B. `conventional_truncation`**: Independent token-based truncation per language (`right`, `left`, `middle_out`, or `head_tail`) to budget `B`. Tracks intact character coverage, mid-character multi-byte cuts, mandatory violations, and cross-language retention asymmetry.
3. **C. `mandatory_preserving_truncation`**: Preserves all required sections (`instruction`, `query`, `designated`) and independently packs the longest feasible prefix of optional context per language within budget `B`. Isolates *mandatory protection* from *cross-language exposure matching*.
4. **D. `matched_context`**: Constrained optimization (`shared_prefix`, `exact_subset`, `exhaustive`, or `greedy_weighted`) selecting the identical aligned optional section set `S ⊆ C` in canonical document order across all languages, preserving mandatory sections `M`, and verifying `exact_token_count(render(l, M ∪ S)) <= B` for every language `l ∈ L`.

## Metrics

| Metric | Definition |
| --- | --- |
| Answer accuracy | Exact/MCQ or substring match with 95% Wilson **score** CI (asymptotic) **and** Clopper-Pearson **exact binomial** CI |
| Cross-language gap | Paired difference (`en - target`) with 95% **document-clustered** bootstrap CI |
| Direct gap-change test | Paired sign-flip permutation test + clustered bootstrap CI on `g_A(i) - g_B(i)` |
| Multiple comparisons | Holm-Bonferroni step-down adjusted p-values |
| Paired condition test | McNemar's test (exact binomial if discordant pairs < 25, else continuity-corrected χ²) |
| Information retention | Weighted fraction of optional context sections retained completely intact (reported separately from partial coverage) |
| Answer-evidence retention | Fraction of annotated `evidence_section_ids` retained intact (computed strictly post-hoc; never read by matchers) |
| Exposure parity ratio | `|intersection| / |union|` of retained optional section sets (`None` when both sets are empty—never disguised as `1.0`) |
| Empty-context count | Count of examples where zero optional context sections survived |
| Sample reporting | All-sample and matched-feasible-sample summaries reported separately |

## Methodological Caveats & Strict Limitations

1. **Structural alignment ≠ semantic equivalence:** Matching `section_id` ensures corresponding document units are kept or dropped together. It does *not* guarantee that translations carry identical semantic nuance, pragmatics, or lexical specificity.
2. **Matched exposure ≠ complete multilingual fairness:** Controlling information exposure isolates one confounding variable (truncation asymmetry). It does *not* correct pretraining data imbalance, morphological fragmentation inside subword streams, attention degradation, or cross-lingual knowledge gaps.
3. **Down-matching tradeoff:** Because matching restricts all languages to sections fitting the tightest (usually highest-fertility) language under budget `B`, higher-efficiency languages (such as English) necessarily lose context they could otherwise fit. Matched-context evaluation is an *experimental control*, not necessarily a deployment-optimal truncation strategy.
4. **Translation provenance:** Datasets must explicitly tag provenance (`human_verified`, `curated_parallel`, `verified_mt`, `unverified_mt`, `synthetic_test`, `unknown`). Unverified machine- or LLM-generated translations trigger warnings (or errors under `--strict-provenance`) and must not be treated as ground truth.
5. **Open-weight scope:** ContextParity only claims exact tokenization and chat-template measurements for locally accessible open-weight tokenizers (e.g., Qwen, Gemma, Llama via Hugging Face). Proprietary/closed-API tokenizers and hidden truncation policies are out of scope unless independently verified.
