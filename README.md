# ContextParity

ContextParity is an experimental open-source Python research library for detecting,
measuring, and controlling unequal information exposure caused by language-dependent
tokenization and context truncation in multilingual LLM evaluations.

## Problem and Motivation

Equivalent text written in different languages can require substantially different
numbers of tokens under subword tokenizers. Under fixed context budgets, independent
token-based truncation removes different amounts of context—and can truncate entire
questions or instructions—across languages. This introduces a confounding variable
into multilingual evaluations where observed score differences may reflect unequal
input exposure rather than model comprehension alone.

## What ContextParity Does

- Computes exact token counts on complete formatted prompts using canonical
  model-specific chat templates (`apply_chat_template(tokenize=True)`).
- Measures non-additivity between full formatted prompts and the sum of
  independently tokenized sections.
- Validates structurally aligned multilingual datasets and translation provenance
  (with strict checks for conflicting weights and unverified translations).
- Simulates four experimental conditions on aligned examples:
  - **A. `full_context`**: uncapped baseline.
  - **B. `conventional_truncation`**: independent `right`, `left`, `middle_out`, or
    `head_tail` truncation with intact character coverage tracking (including
    mid-character multi-byte UTF-8 cuts in Devanagari).
  - **C. `mandatory_preserving_truncation`**: preserves required sections
    (`instruction`, `query`, `designated`) and packs context independently per
    language.
  - **D. `matched_context`**: selects the exact same set of aligned optional
    sections across all languages in canonical document order within budget.
- Reports separated metrics for budget compliance, mandatory retention, full vs.
  partial context retention, post-hoc answer-evidence retention, empty-context
  counts (`exposure_parity_ratio=None` when both sets are empty), infeasibility
  status, optimality status, runtime, and peak memory.
- Provides paired statistical utilities: Wilson score CIs (asymptotic),
  Clopper-Pearson exact binomial CIs, document-clustered bootstrap CIs,
  McNemar's test, paired permutation tests, direct gap-change tests, and
  Holm-Bonferroni multiple-comparison adjustment.

## Technical Approach

- **Exact full-input verification:** Matching solvers never assume per-section token
  counts are additive. Every candidate is verified against the complete formatted
  input across all languages using a count-only `_ExactVerifier` cache (full
  `FormattedPrompt` objects are materialized only for mandatory baselines and the
  winning subset).
- **Sound optimality & infeasibility status:** Unproven merge-bound pruning is
  omitted. Solvers distinguish `exact_proven`, `monotone_proven`,
  `monotone_assumed`, `bounded_search`, `heuristic`, `infeasible_proven`, and
  `mandatory_only_overflow`.
- **Canonical token-ID inference:** `HuggingFaceCausalLMRunner.generate_from_token_ids()`
  passes verified `token_ids` and `attention_mask` directly to `model.generate()`
  (CPU / CUDA / Apple Silicon MPS), enforces
  `input_tokens + max_new_tokens <= effective_context_limit`, decodes strictly
  generated tokens (`[input_len:]`), and defaults to `trust_remote_code=False`.
- **No answer leakage:** `evidence_section_ids` and `reference_answer` are never
  read by matching algorithms; evidence retention is computed strictly post-hoc.

## Installation

Core library (CPU-only: `numpy`, `pydantic`, `PyYAML`, `scipy`):

```bash
pip install .
```

Optional extras:

```bash
pip install ".[hf]"    # Hugging Face tokenizers and chat templates
pip install ".[eval]"  # Hugging Face + PyTorch + Accelerate (CPU/CUDA/MPS)
pip install ".[dev]"   # pytest, hypothesis, ruff, mypy
```

For exact research environment reproduction, see
[`requirements-research.lock`](requirements-research.lock).

## Quick Start

### CLI

```bash
# Validate dataset alignment, weights, and provenance
contextparity validate data/benchmarks/belebele_multidoc_200_en_hi_mr.jsonl \
  --languages en,hi,mr --strict-provenance --strict-weights

# Simulate conventional right truncation (offline diagnostic byte baseline)
contextparity simulate data/examples/aligned_en_hi_mr.jsonl \
  --budget 800 --strategy right --tokenizer utf8_bytes

# Run constrained shared-prefix matching (offline diagnostic byte baseline)
contextparity match data/examples/aligned_en_hi_mr.jsonl \
  --budget 800 --strategy shared_prefix --tokenizer utf8_bytes

# Export matched dataset and JSON audit report
contextparity audit data/examples/aligned_en_hi_mr.jsonl \
  --budget 800 --tokenizer utf8_bytes --output-dir results/demo

# Run a pinned multi-budget audit using Qwen2.5-1.5B-Instruct tokenizer
contextparity evaluate --config configs/belebele_200_qwen25_15b.yaml
```

### Python API

```python
from contextparity import (
    detect_truncation_discrepancy,
    load_dataset,
    load_tokenizer,
    match_context,
    simulate_example_truncation,
)

examples = load_dataset("data/examples/aligned_en_hi_mr.jsonl")
tokenizer = load_tokenizer("utf8_bytes")  # or "hf:Qwen/Qwen2.5-1.5B-Instruct"

trunc = simulate_example_truncation(examples[0], tokenizer, budget=800, strategy="right")
disc = detect_truncation_discrepancy(examples[0], trunc)
print(disc.retention_gap, disc.exposure_parity_ratio, disc.mandatory_violations)

matched = match_context(examples[0], tokenizer, budget=800, strategy="shared_prefix")
print(matched.feasible, matched.optimality_status, matched.selected_section_ids)
```

## Supported Models and Tokenizers

- **Tested real Hugging Face tokenizers:**
  - `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`)
  - `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- **Tested real open-weight inference:**
  - `Qwen/Qwen2.5-0.5B-Instruct` on Apple Silicon MPS (`float16`).
  - `Qwen/Qwen2.5-1.5B-Instruct` weights were not evaluated due to transient
    unauthenticated Hugging Face CDN download failures (`HTTP 500` / `ReadTimeout`).
- **Configured but not executed locally (gated repos requiring `HF_TOKEN`):**
  - `google/gemma-2-2b-it`
  - `meta-llama/Llama-3.2-1B-Instruct`
- **Synthetic diagnostic tokenizers (for tests/CI only, NOT exact model tokenizers):**
  - `ByteTokenizerAdapter` (`utf8_bytes`)
  - `PairMergeTestTokenizer`

ContextParity supports locally accessible open-weight tokenizers only and makes no
claims about proprietary API tokenization or hidden truncation policies.

## Verified Results

All numbers below come directly from committed JSON artifacts in `results/`.

### Actual Tokenizer Audit (`Qwen/Qwen2.5-1.5B-Instruct`, `n=200`, 600 prompts)
Derived `facebook/belebele` benchmark (`eng_Latn`, `hin_Deva`, `mar_Deva`,
revision `c8e56b6fb6e58e7000e648ffb8828375ac7c059b`):
- English: mean `603.0`, median `598.0` tokens (`415–859`).
- Hindi: mean `2,529.3`, median `2,479.5` tokens (`4.20×` mean vs. English).
- Marathi: mean `2,617.5`, median `2,565.0` tokens (`4.34×` mean vs. English).
- Non-additivity: `600/600` prompts non-additive (`+13` to `+17`, mean `+13.60`).
- Zero feasible budget violations across audited budgets (`589`, `1495`, `2401`, `2742`).

### Actual Controlled MPS Experiment (`Qwen/Qwen2.5-0.5B-Instruct`, `n=60`)
- Baseline controls (`no_context` / `gold_passage` / `full_context`):
  - English: `0.300` / `0.467` / `0.500`
  - Hindi: `0.250` / `0.200` / `0.217` (severe `"D"` option bias: `D=49..53/60` even with gold passage alone)
  - Marathi: `0.267` / `0.333` / `0.350` (`"C"` predicted `0/60` times across all conditions)
- At `budget=1495` (`0` empty contexts):
  - `conv_trunc` (B): HI/MR scored `0.000` with `60/60` `INVALID` outputs matching `60/60` truncated queries.
  - `mand_pres` (C): `EN=0.500 / HI=0.150 / MR=0.283` (evidence retention `1.00 / 0.467 / 0.450`).
  - `matched` (D): `EN=0.250 / HI=0.150 / MR=0.283` (evidence retention `0.450` all three).
  - Holm-adjusted `C → D` gap reductions (`en-hi` and `en-mr`: `0.250`, `p_adj=0.0075`) occurred solely because English accuracy dropped `-0.250` (`p_adj=0.0149`) when excess evidence was removed—not because Hindi or Marathi improved.
- At `budget=2401`: `C → D` gap changes were not statistically significant (`en-hi p_adj=0.1479`, `en-mr p_adj=0.1266`).

### `_ExactVerifier` Memory Optimization (`Qwen/Qwen2.5-0.5B-Instruct`, `k=2..10`)
Switching `_ExactVerifier` to a count-only cache reduced Python `tracemalloc` peak
for `k=10` `exact_subset` from `80.07 MiB` to `0.60 MiB` (`134.3×` lower) and runtime
from `1,607.70 ms` to `1,235.51 ms` (`−23.1%`), with identical optima, verification
call counts, and `exact_proven` status (process `ru_maxrss = 426.0 MiB`).

### Synthetic Diagnostics
`data/examples/aligned_en_hi_mr.jsonl`, `utf8_bytes`, `PairMergeTestTokenizer`, and
`EvidencePresenceOracle` exist strictly for automated tests and CLI smoke checks and
are never reported as model performance.

## Reproducibility

```bash
# Run full quality checks
ruff check src tests scripts
mypy src/contextparity
pytest -v
python -m build --no-isolation --outdir dist/

# Rebuild pinned Belebele benchmark
python scripts/build_belebele_dataset.py --n-examples 200 --num-passages 5 --seed 42 \
  --revision c8e56b6fb6e58e7000e648ffb8828375ac7c059b \
  --output data/benchmarks/belebele_multidoc_200_en_hi_mr.jsonl \
  --manifest data/benchmarks/belebele_multidoc_200_manifest.json

# Run scaling benchmark
python scripts/run_scaling_benchmark.py --ks 2,4,6,8,10 \
  --output results/algorithm_scaling_qwen25_after.json
```

See [`docs/research_report.md`](docs/research_report.md),
[`docs/architecture.md`](docs/architecture.md), and
[`docs/methodology.md`](docs/methodology.md) for full details.

## Limitations

- This is an **experimental research library**, not a production fairness suite.
- Structural section alignment does not guarantee semantic equivalence across translations.
- Matched information exposure does not address pretraining imbalance, tokenization
  fragmentation, or model competence gaps (e.g., Qwen2.5-0.5B Hindi `"D"` bias).
- The derived Belebele multi-passage benchmark stacks independent FLORES-200 passages
  (`250/393` distractor links reused, `max_uses=7`); clustered bootstrap clusters by
  gold `document_id` only.
- Short 3-sentence prompt instructions were authored by ContextParity rather than
  professionally back-translated.
- Only `Qwen2.5-0.5B-Instruct` inference has been executed locally so far; broader
  empirical claims require larger models (`1.5B–8B+`) and additional families.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md),
and [`SECURITY.md`](SECURITY.md).

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## References

- Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023. https://arxiv.org/abs/2305.15425
- Hengle, A., Bajpai, P., Dan, S., & Chakraborty, T. (2025). *Multilingual Needle in a Haystack: Investigating Long-Context Behavior of Multilingual Large Language Models.* NAACL 2025. https://aclanthology.org/2025.naacl-long.267/
- Bandarkar, L. et al. (2023). *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants.* https://arxiv.org/abs/2308.16884
- Brahma, S. et al. (2025). *Multilingual Tokenization through the Lens of Indian Languages.* https://arxiv.org/abs/2506.17789
- EleutherAI LM Evaluation Harness: https://github.com/EleutherAI/lm-evaluation-harness
- Hugging Face Transformers: https://github.com/huggingface/transformers

## Licensing

- **Software (`src/`, `tests/`, `scripts/`, `configs/`, `docs/`):** MIT License — see [`LICENSE`](LICENSE).
- **Derived `facebook/belebele` datasets (`data/benchmarks/`):** CC BY-SA 4.0 — see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Referenced model weights/tokenizers:** Not redistributed; governed by their upstream licenses.
