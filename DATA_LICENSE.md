# Dataset Licensing & Attribution

The **ContextParity software library** (`src/`, `tests/`, `scripts/`, `configs/`, `docs/`)
is licensed under the **MIT License** (see [LICENSE](LICENSE)).

**Datasets stored under `data/benchmarks/` are NOT covered by the MIT License.**
They remain governed by their original upstream licenses:

## `data/benchmarks/belebele_multidoc_en_hi_mr.jsonl` & `belebele_multidoc_200_en_hi_mr.jsonl`

- **Source dataset:** [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele)
- **Pinned revision:** `c8e56b6fb6e58e7000e648ffb8828375ac7c059b`
- **Upstream license:** **Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`)**
- **Citation:** Bandarkar, L., Liang, D., Muller, B., Artetxe, M., Shukla, S. N., Husa, D., Goyal, N., Krishnan, A., Zettlemoyer, L., & Khabsa, M. (2023). *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants.* arXiv:2308.16884.
- **Modifications by ContextParity:** Passages from FLORES-200 (`eng_Latn`, `hin_Deva`, `mar_Deva`) were packed into 5-passage examples (1 target passage + 4 distractor passages from distinct links) with a short 3-sentence prompt instruction wrapper. Under CC BY-SA 4.0, adapted dataset derivatives distributed in this repository must retain attribution and are shared under **CC BY-SA 4.0** (ShareAlike).

## `data/examples/aligned_en_hi_mr.jsonl`

- Synthetic software-testing examples authored for ContextParity unit tests and CLI smoke checks (`provenance: "synthetic_test"`). Covered under the repository **MIT License**.

## Open-Weight Model Weights & Tokenizers

Model weights/tokenizers referenced in configs/scripts (e.g., `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `google/gemma-2-2b-it`, `meta-llama/Llama-3.2-1B-Instruct`) are **not** distributed in this repository and remain subject to their respective upstream model licenses.
