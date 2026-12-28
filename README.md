# ContextParity

**Research-grade evaluation infrastructure to detect, measure, and control unequal information exposure caused by language-dependent tokenization and context truncation in multilingual LLMs.**

Equivalent passages translated across English, Hindi, and Marathi frequently expand by **4.2×–4.4×** under real Qwen2.5 subword tokenizers. Under fixed context budgets, conventional truncation silently removes different amounts of context—and often entire queries—across languages, confounding multilingual evaluation comparisons.

ContextParity provides:
1. **Canonical HF tokenization & chat templates** (`apply_chat_template(tokenize=True)` preventing double-BOS bugs, automatic system-role folding, repeated-span ambiguity detection, and non-additivity auditing).
2. **Verified token-ID model inference** (feeds exact audited `token_ids` and `attention_mask` directly to `model.generate()` on CPU / CUDA / Apple Silicon MPS with zero re-tokenization and explicit `input + output <= effective_context_limit` checks).
3. **Four controlled experimental conditions:**
   - **A:** `full_context`
   - **B:** `conventional_truncation` (`right`, `left`, `middle_out`, `head_tail`, with Devanagari mid-character UTF-8 cut detection)
   - **C:** `mandatory_preserving_truncation` (isolates instruction/query protection from cross-language matching)
   - **D:** `matched_context` (`shared_prefix`, `exact_subset`, `exhaustive` oracle, `greedy_weighted`)
4. **Sound algorithmic status reporting:** removes unproven merge-bound pruning and clearly distinguishes `exact_proven`, `monotone_proven`, `monotone_assumed`, `bounded_search`, `heuristic`, `infeasible_proven`, and `mandatory_only_overflow`.
5. **Statistical rigor:** Wilson score CIs (labeled asymptotic, not exact), Clopper-Pearson exact binomial CIs, document-clustered bootstrap CIs, McNemar's test, paired permutation tests, **direct gap-change tests**, and Holm-Bonferroni multiple-comparison adjustment—reporting all-sample and matched-feasible subsets separately.
6. **Separated metrics:** budget compliance, mandatory retention, full vs. partial context retention, post-hoc answer-evidence retention, empty-context counts (`exposure_parity_ratio=None` when both empty), infeasibility status, optimality status, runtime, and peak memory.

## Verified Pilot Highlight (`facebook/belebele`, Qwen2.5)

- **Real token expansion (`Qwen2.5-1.5B-Instruct@989aa7980e`, `n=200`, 600 prompts):** EN median `598`, HI median `2,479.5` (**4.20×** mean), MR median `2,565` (**4.34×** mean); **600/600** prompts non-additive (`+13` to `+17` tokens).
- **Controlled MPS evaluation (`Qwen2.5-0.5B-Instruct@7ae557604a`, `n=60`):** `no_context` / `gold_passage` / `full_context` controls confirmed HI `"D"` option bias even on gold passages (`gold_passage` HI `0.200`, `D=53/60`). Under `budget=1495`, `C→D` reduced gaps (`en-hi` and `en-mr` by `0.250`, Holm `p_adj=0.0075`) **solely by dropping English from `0.500 → 0.250`** when removing excess evidence—not by improving HI/MR. See [docs/research_report.md](docs/research_report.md).
- **Memory optimization (`_ExactVerifier` count-only cache):** At `k=10` `exact_subset`, Python `tracemalloc` peak dropped **`80.07 → 0.60 MiB` (134.3×)** and runtime improved **`23.1%`** with identical optima and proofs.

## Installation

```bash
# Core library (CPU-only: numpy, pydantic, PyYAML, scipy)
pip install .

# With Hugging Face tokenizers & chat templates
pip install ".[hf]"

# With PyTorch/Accelerate model inference (CPU/CUDA/MPS)
pip install ".[eval]"

# Development & testing
pip install ".[dev]"
```

## Quick Start

```bash
# Validate a dataset strictly (provenance + section weights)
contextparity validate data/benchmarks/belebele_multidoc_en_hi_mr.jsonl \
  --languages en,hi,mr --strict-provenance --strict-weights

# Run a multi-budget A/B/C/D audit from YAML config
contextparity evaluate --config configs/belebele_qwen25.yaml

# Run real tokenizer + Apple Silicon MPS / CUDA / CPU pilot experiment
python scripts/run_real_experiment.py \
  --dataset data/benchmarks/belebele_multidoc_en_hi_mr.jsonl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --n-eval 30 --max-new-tokens 8
```

## Documentation & Governance

- [Architecture](docs/architecture.md)
- [Methodology & Caveats](docs/methodology.md)
- [Research & Empirical Audit Report](docs/research_report.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Citation Metadata](CITATION.cff)
- [License (MIT — software only)](LICENSE)
- [Dataset Licensing & Attribution (CC BY-SA 4.0)](DATA_LICENSE.md)
- [Pinned Research Environment Lock](requirements-research.lock)

## Honest Caveats

- Structural section alignment ≠ semantic equivalence.
- Matched information exposure ≠ complete multilingual fairness.
- Unverified MT/LLM translations must never be labeled `human_verified`.
- ContextParity supports accessible open-weight tokenizers only; it makes no claims about hidden proprietary tokenization or truncation policies.
