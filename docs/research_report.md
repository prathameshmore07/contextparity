# ContextParity Research & Empirical Audit Report (v0.2.0)

> **Classification of evidence:**
> - **Actual empirical results:** Real `Qwen/Qwen2.5-0.5B-Instruct` & `Qwen/Qwen2.5-1.5B-Instruct` tokenizer audits (`n=60` aligned examples, 180 prompts), algorithm scaling (`k=2..10`), and real `Qwen/Qwen2.5-0.5B-Instruct` pilot inference on Apple Silicon MPS (`n=30` examples, 4 conditions, 4 budgets) using human-translated `facebook/belebele` (`eng_Latn`, `hin_Deva`, `mar_Deva`, CC-BY-SA-4.0).
> - **Synthetic diagnostic results:** Unit tests, Hypothesis property-based tests, `utf8_bytes` baseline, and `EvidencePresenceOracle` pipeline checks in `data/examples/aligned_en_hi_mr.jsonl` — used exclusively for software verification, never presented as LLM performance.

---

## 1. Real Dataset & Provenance

Built via `scripts/build_belebele_dataset.py --n-examples 60 --num-passages 5 --seed 42`:
- **Source:** `facebook/belebele` (CC-BY-SA-4.0), Bandarkar et al. (2023).
- **Splits:** `eng_Latn`, `hin_Deva`, `mar_Deva` (900/900 answer-key-verified items; 488 unique passage links).
- **Sample:** 60 aligned 5-passage examples (60 unique `document_id` links; balanced gold positions: 20 early, 20 middle, 20 late).
- **SHA-256:** `b26d177d1432f3862756b2cac11c8cad1a70c3975754f67af6428f35cb4ac2d6` (manifest: `data/benchmarks/belebele_multidoc_manifest.json`).
- **Validation:** `contextparity validate --languages en,hi,mr --strict-provenance --strict-weights` → `valid: true`, `errors: []`, `warnings: []`, `60/60 human_verified` per language.
- **Explicit limitations:** Distractor passages are stacked from independent FLORES-200 links (testing context retention under truncation rather than naturally cohesive long documents); short 3-sentence prompt instructions were authored by ContextParity; structural alignment does not guarantee perfect semantic equivalence.

---

## 2. Real Tokenizer Audit (`Qwen/Qwen2.5-1.5B-Instruct`, `n=60`)

Artifact: `results/real_qwen25_15b_audit/tokenizer_and_matching_audit.json`
(`is_fast=True`, `has_chat_template=True`, `bos_token=None`, `eos_token="<|im_end|>"`, `pad_token="<|endoftext|>"`, `canonical_template_id_prompts=180/180`, `ambiguous_span_prompts=0`, `system_role_folded_prompts=0`).

| Language | Mean tokens | Median | P25–P75 | Min–Max | Mean ratio vs. EN (Min–Max) |
| --- | ---: | ---: | ---: | ---: | --- |
| English (`eng_Latn`) | 594.3 | 589.0 | 553.8–639.8 | 422–804 | 1.00× |
| Hindi (`hin_Deva`) | 2,499.2 | 2,401.0 | 2,319.0–2,674.8 | 1,808–3,311 | **4.21×** (3.65×–4.68×) |
| Marathi (`mar_Deva`) | 2,586.3 | 2,547.5 | 2,398.3–2,741.5 | 1,912–3,516 | **4.35×** (3.73×–4.82×) |

**Non-additivity confirmed on 180/180 (100%) real chat-templated prompts:** `additivity_delta` ranged from `+13` to `+17` tokens (mean `+13.6`).

### Budget Audit Across Conditions B / C / D (`n=60`)

| Budget | Cond B (`right`) consistent / gap / mand. viol. | Cond C (mand.-preserving) gap / mand. viol. | Cond D (`matched_context`) retention (all 3) / empty / status |
| ---: | --- | --- | --- |
| 589 | `0.00` / `0.807` / **`60/60`** | `0.850` / `0/60` | `0.033` / **`50/60 empty`** / `60 exact_proven` |
| 1,495 | `0.00` / `0.480` / **`60/60`** | `0.553` / `0/60` | `0.447` / `0/60` / `60 exact_proven` |
| 2,401 | `0.25` / `0.103` / **`45/60`** | `0.177` / `0/60` | `0.823` / `0/60` / `60 exact_proven` |
| 2,742 | `0.75` / `0.040` / **`15/60`** | `0.060` / `0/60` | `0.940` / `0/60` / `60 exact_proven` |

Zero budget violations across all feasible matched outputs (`feasible_budget_violations = 0`).

---

## 3. Real Pilot LLM Evaluation (`Qwen/Qwen2.5-0.5B-Instruct`, Apple Silicon MPS, `n=30`)

Artifacts: `results/real_qwen25_05b/llm_eval_budget_{589,1495,2401,2742}.json`.
- Exact verified `token_ids` and `attention_mask` passed directly via `generate_from_token_ids()` (zero re-tokenization, `do_sample=False`, `max_new_tokens=8`, `effective_context_limit=32768`, `0` context-limit overflows).
- Condition A (`full_context`): `EN = 0.467`, `HI = 0.200`, `MR = 0.367` (gaps: `en-hi = +0.267`, `en-mr = +0.100`).

| Budget | Cond B (`right`) acc EN/HI/MR (mv) | Cond C (mand.-pres.) acc EN/HI/MR (ev EN/HI/MR) | Cond D (`matched`) acc EN/HI/MR (ev all 3, empty) | Gap Δ `en-hi` C→D (Holm `p_adj`) | Gap Δ `en-mr` C→D (Holm `p_adj`) |
| ---: | --- | --- | --- | --- | --- |
| 589 | `0.200 / 0.000 / 0.000` (13/30/30) | `0.367 / 0.200 / 0.367` (`0.87/0.10/0.07`) | `0.233 / 0.200 / 0.367` (`0.07`, **24/30 empty**) | `+0.133` (`p_adj=0.7779`) | `+0.133` (`p_adj=0.7779`) |
| **1,495** | `0.467 / 0.000 / 0.000` (0/30/30) | `0.467 / 0.067 / 0.300` (`1.00/0.50/0.50`) | **`0.167 / 0.067 / 0.300`** (`0.50`, 0 empty) | **`+0.300` (`p_adj=0.0220`)** | **`+0.300` (`p_adj=0.0220`)** |
| 2,401 | `0.467 / 0.100 / 0.100` (0/13/23) | `0.467 / 0.200 / 0.300` (`1.00/0.83/0.77`) | `0.400 / 0.167 / 0.300` (`0.77`, 0 empty) | `+0.033` (`p_adj=1.0000`) | `+0.067` (`p_adj=1.0000`) |
| 2,742 | `0.467 / 0.200 / 0.333` (0/6/6) | `0.467 / 0.233 / 0.333` (`1.00/0.93/0.93`) | `0.367 / 0.233 / 0.333` (`0.93`, 0 empty) | `+0.100` (`p_adj=1.0000`) | `+0.100` (`p_adj=1.0000`) |

### Crucial Honest Interpretation & Failure Analysis

1. **Query truncation explains Condition B's collapse:** At `budget=1495`, `conventional_truncation` produced `30/30 INVALID` outputs in both Hindi and Marathi purely because the MCQ query was cut off at the right end.
2. **Matching reveals unequal-exposure confounding at `budget=1495`:** Even after protecting queries (Condition C), `matched_context` (Condition D) significantly reduced **both** `en-hi` (`0.400 → 0.100`, 95% clustered CI `[+0.133, +0.467]`, `p_adj=0.0220`) and `en-mr` (`0.167 → -0.133`, CI `[+0.133, +0.467]`, `p_adj=0.0220`). **Crucially, this happened because English *dropped* from `0.467` to `0.167` (`diff=-0.300`, McNemar `p=0.0117`, `p_adj=0.0586`) when stripped of 50% evidence—NOT because Hindi or Marathi improved.**
3. **Model-competence failure mode caught via raw output inspection:** At `budget=1495`, `Qwen2.5-0.5B-Instruct` collapsed to predicting **`"D"` for all `30/30` Hindi examples** under both Conditions C and D (yielding `0.067` accuracy, below 25% chance). This demonstrates why ContextParity must be paired with raw-output auditing and stronger multilingual models (e.g., 1.5B–8B) before drawing model-ranking conclusions.
4. **Null results at high budgets & empty contexts at low budgets:** At `budget=2401` and `2742`, C→D gap changes were statistically insignificant (`p_adj=1.0000`). At `budget=589`, `24/30` matched examples retained **zero** optional passages (explicitly flagged `empty_context_retained=True`, `exposure_parity_ratio=None`).

---

## 4. Algorithm Scaling Benchmark (`Qwen/Qwen2.5-0.5B-Instruct`, `k=2..10`)

Artifact: `results/algorithm_scaling_qwen25.json` (`scripts/run_scaling_benchmark.py`, budget set to mandatory + 55% of max context delta, alternating weights `1,2,3`):

| `k` | `shared_prefix` obj (gap, ms, MB) | `greedy_weighted` obj (gap, ms, MB) | `exact_subset` obj (gap, ms, MB, status) | `exhaustive` obj (ms, MB) |
| ---: | --- | --- | --- | --- |
| 2 | `1.0` (gap `1.0`, `7.7 ms`, `0.37 MB`) | `2.0` (`0.0`, `9.7 ms`, `0.50 MB`) | `2.0` (`0.0`, `10.6 ms`, `0.48 MB`, `exact_proven`) | `2.0` (`9.5 ms`, `0.48 MB`) |
| 4 | `1.0` (gap `3.0`, `18.5 ms`, `0.88 MB`) | `4.0` (`0.0`, `22.9 ms`, `1.04 MB`) | `4.0` (`0.0`, `44.5 ms`, `2.14 MB`, `exact_proven`) | `4.0` (`44.6 ms`, `2.14 MB`) |
| 6 | `3.0` (gap `5.0`, `28.1 ms`, `1.51 MB`) | **`7.0` (gap `1.0`, `40.1 ms`, `1.78 MB`)** | `8.0` (`0.0`, `161.0 ms`, `7.89 MB`, `exact_proven`) | `8.0` (`157.1 ms`, `7.88 MB`) |
| 8 | `7.0` (gap `3.0`, `35.6 ms`, `2.00 MB`) | `10.0` (`0.0`, `51.6 ms`, `2.70 MB`) | `10.0` (`0.0`, `478.0 ms`, `25.13 MB`, `exact_proven`) | `10.0` (`492.8 ms`, `25.11 MB`) |
| 10 | `7.0` (`60.4 ms`, `3.11 MB`) | `13.0` (`80.5 ms`, `3.86 MB`) | `13.0` (`1607.7 ms`, **`83.96 MB`**, `exact_proven`) | *(skipped > 2⁸)* |

**Measured engineering bottleneck:** Caching full `FormattedPrompt` objects inside `_ExactVerifier` uses `83.96 MB` at `k=10` (`678` verifier calls) because every cached entry stores `formatted_text`, `token_ids`, `attention_mask`, and `section_spans`. A count-only cache during search (materializing full prompts once at return) is the natural future optimization for `k >= 12`.

---

## 5. Remaining Limitations & Blockers

- **Gemma / Llama models not yet executed:** `google/gemma-2-2b-it` and `meta-llama/Llama-3.2-1B-Instruct` are gated on Hugging Face and require an authenticated `HF_TOKEN` + license acceptance (absent in this environment).
- **Small pilot sample & 0.5B model competence:** `n=30` on `Qwen2.5-0.5B-Instruct` is a pilot test; follow-up evaluations should run `n >= 200` on stronger multilingual open-weight models (`1.5B–8B`).
- **HF revision pinning:** Unauthenticated downloads returned `_commit_hash=None` in `init_kwargs`; users reproducing experiments should pass explicit `--revision <commit_sha>`.
- **External CI not executed remotely:** Local tests/build pass; no remote GitHub repository was pushed without authorization.
