# ContextParity Architecture

ContextParity is organized as a modular, CPU-compatible Python library with optional Hugging Face and PyTorch dependencies isolated behind lazy imports.

```text
src/contextparity/
├── schemas.py       # Strict Pydantic v2 models (sections, variants, budgets, reports)
├── tokenization.py  # TokenizerAdapter protocol, HF wrapper, byte baseline, non-additivity audit
├── dataset.py       # JSON/JSONL loader, structural alignment & provenance validator
├── truncation.py    # Conventional truncation simulator (right/left/middle_out/head_tail)
├── discrepancy.py   # Cross-language exposure discrepancy detector & batch aggregator
├── matching.py      # Constrained context-matching (shared_prefix, exact_subset, greedy_weighted)
├── inference.py     # Optional HF causal LM runner (CPU/CUDA/MPS) + callable/oracle runners
├── stats.py         # Wilson CIs, bootstrap CIs, McNemar's test, paired permutation tests
├── evaluation.py    # End-to-end audit & paired 3-condition experiment runner + exporters
├── cli.py           # argparse CLI: validate | simulate | match | audit | evaluate
└── utils.py         # Seeding, SHA-256 hashing, JSON/JSONL I/O, runtime & memory profiling
```

## Key Architectural Decisions

### 1. Exact Full-Input Validation (Never Assume Additivity)
Subword tokenizers (BPE, Unigram, WordPiece) merge characters across section boundaries, and chat templates insert special tokens, role markers, and generation prompts. Consequently:

$$\text{len}(\text{tok}(\text{render}(M \cup S))) \neq \sum_{s \in M \cup S} \text{len}(\text{tok}(s))$$

`tokenization.build_prompt()` always renders the complete prompt (including chat template, separators, special tokens, and optional generation prompt) and tokenizes that complete string. `matching.py` validates every candidate returned by every solver through `_ExactVerifier`, which caches complete formatted prompts.

### 2. Lazy Isolation of Heavy ML Dependencies
Core functionality requires only `numpy`, `pydantic`, `PyYAML`, and `scipy`. `transformers` and `torch` are imported lazily inside `HuggingFaceTokenizerAdapter` and `HuggingFaceCausalLMRunner`, keeping installation lightweight and CI fast on CPU-only runners.

### 3. Explicit Distinction Between Exact and Synthetic Backends
Every `TokenizerAdapter` exposes `is_exact_model_tokenizer: bool`:
- `HuggingFaceTokenizerAdapter` → `True` (real model tokenizer & native chat template)
- `ByteTokenizerAdapter` → `False` (deterministic UTF-8 byte baseline for offline tests/CI)
- `PairMergeTestTokenizer` → `False` (synthetic test tokenizer for non-additivity verification)

Similarly, `EvidencePresenceOracle` in `inference.py` is explicitly documented as a synthetic diagnostic runner for software verification, never a language model.

### 4. Exact Verification, Removal of Unproven Bounds & Honest Status Reporting
- Unproven heuristic merge-saving bounds (`merge_saving_bound_per_section`) have been removed.
- `shared_prefix` scans top-down (`p = k, k-1, ..., 0`) by default (`optimality_status="exact_proven"` even under non-monotonic BPE merges). `assume_monotone=True` enables `O(log k)` binary search labeled `"monotone_proven"` (for `ByteTokenizerAdapter`) or `"monotone_assumed"` (for subword tokenizers).
- `exact_subset` uses exhaustive enumeration for tractable `k <= exhaustive_max_sections` on non-monotone tokenizers (`"exact_proven"`), and otherwise branch-and-bound with NO unsafe merge pruning (`"bounded_search"` if `max_nodes` is hit).
- `exhaustive` enumerates all `2^k` subsets directly as a correctness oracle (and even discovers non-monotonic dips below budget after mandatory-only overflow).
- `optimality_proven=True` is set ONLY for `"exact_proven"`, `"monotone_proven"`, and `"infeasible_proven"`. Mandatory overflow on a non-monotone tokenizer reports `infeasibility_status="mandatory_only_overflow"` instead of claiming proven infeasibility.

### 5. Canonical HF Chat-Template Tokenization & Zero Re-Tokenization Inference
- `HuggingFaceTokenizerAdapter.render_and_tokenize_chat()` uses `apply_chat_template(tokenize=True)` directly to avoid double-BOS bugs and folds `system` messages into the leading `user` message (setting `system_role_folded=True`) if a template rejects `system`.
- `HuggingFaceCausalLMRunner.generate_from_token_ids()` feeds those exact audited `token_ids` and `attention_mask` directly into `model.generate()`, enforces `input_tokens + max_new_tokens <= effective_context_limit`, and decodes strictly `[input_len:]`.

### 6. Honest Separation of Controls & Ambiguity
- Repeated section text sets `SectionSpan.ambiguous=True` and `FormattedPrompt.spans_unambiguous=False`.
- Conflicting section weights raise `ValueError` under the default `weight_policy="error"` (overridable via `"reference"` or `"mean"`).
- `evidence_section_ids` and `reference_answer` are never read by any matching algorithm; `answer_evidence_retention` is computed strictly post-hoc.
