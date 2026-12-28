# Changelog

All notable changes to ContextParity are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-28

Initial public pre-release of ContextParity as an experimental research library.
(Internal development snapshots prior to public publication used `0.2.0` before
normalizing the first public release to `0.1.0`.)

### Added
- Pydantic v2 schemas (`contextparity.schemas`) enforcing mandatory section roles
  (`instruction`, `query`, `designated`), unique section IDs, and explicit
  translation provenance tracking.
- Model-specific tokenization engine (`contextparity.tokenization`):
  - `HuggingFaceTokenizerAdapter` using canonical `apply_chat_template(tokenize=True)`
    to avoid double-BOS bugs, with automatic `system`-role folding when required.
  - `ByteTokenizerAdapter` (`utf8_bytes`) and `PairMergeTestTokenizer` explicitly
    flagged as non-exact diagnostic backends.
  - Shared `count_prompt_tokens()` path, `measure_non_additivity()` auditing, and
    repeated-section span-ambiguity detection.
- Multilingual dataset alignment and validation (`contextparity.dataset`) with
  explicit `weight_policy` (`error`, `reference`, `mean`), `--strict-provenance`,
  and `--strict-weights`.
- Truncation and packing simulators (`contextparity.truncation`) for conventional
  truncation (`right`, `left`, `middle_out`, `head_tail`) with multi-byte
  UTF-8 intact-character coverage tracking, plus Condition C
  (`mandatory_preserving_truncation`).
- Cross-language discrepancy detector (`contextparity.discrepancy`) reporting
  retention gap, pairwise Jaccard, asymmetric sections, mandatory/budget
  violations, and `exposure_parity_ratio=None` when both retained sets are empty.
- Constrained context-matching algorithms (`contextparity.matching`) with a
  count-only `_ExactVerifier` cache: `shared_prefix` (default exact top-down scan),
  `exact_subset`, `exhaustive` oracle, and `greedy_weighted`, reporting sound
  `optimality_status` and `infeasibility_status` semantics.
- Model inference engine (`contextparity.inference`) with
  `HuggingFaceCausalLMRunner.generate_from_token_ids()` (CPU/CUDA/MPS, zero
  re-tokenization, context-limit validation, greedy decoding, `trust_remote_code=False`).
- Statistical analysis (`contextparity.stats`): Wilson score CIs (asymptotic),
  Clopper-Pearson exact binomial CIs, deterministic and document-clustered
  bootstrap CIs, McNemar's test, paired permutation test, direct gap-change tests,
  and Holm-Bonferroni adjustment, reporting all-sample and matched-feasible subsets
  separately.
- Evaluation runner (`contextparity.evaluation`) and CLI (`contextparity.cli`):
  `validate`, `simulate`, `match`, `audit`, and `evaluate`.
- Pinned derived `facebook/belebele` (`eng_Latn`, `hin_Deva`, `mar_Deva`,
  CC BY-SA 4.0) 60- and 200-example aligned multi-passage benchmarks with manifests
  and SHA-256 hashes (separate from the MIT software license; see `DATA_LICENSE.md`).
- Reproducible audit scripts, pilot artifacts for `Qwen/Qwen2.5-0.5B-Instruct`
  and `Qwen/Qwen2.5-1.5B-Instruct` tokenizer audits, `k=2..10` memory/runtime
  scaling benchmarks, and 47 unit/regression/property-based tests.
