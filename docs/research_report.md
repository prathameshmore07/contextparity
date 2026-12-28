# ContextParity Final Validation & Research Report (v0.2.0)

> **Evidence classification:**
> - **Actual empirical results:** Pinned `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) `n=200` tokenizer audit; pinned `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`) `n=30` (4 budgets) and `n=60` controlled MPS evaluations (including `no_context` and `gold_passage` controls); `k=2..10` `_ExactVerifier` before/after memory & runtime benchmarks.
> - **Synthetic diagnostic results:** Unit tests, Hypothesis brute-force optimality proofs, `utf8_bytes`, `PairMergeTestTokenizer`, and `EvidencePresenceOracle` checks.

---

## 1. Pinned Revisions & Licensing Separation

| Asset | Identifier / Revision | License |
| --- | --- | --- |
| Software library | ContextParity `v0.2.0` (`requirements-research.lock`, 67 packages) | MIT ([LICENSE](../LICENSE)) |
| Public dataset | `facebook/belebele` @ `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` | **CC BY-SA 4.0** ([DATA_LICENSE.md](../DATA_LICENSE.md)) |
| 60-example benchmark | `data/benchmarks/belebele_multidoc_en_hi_mr.jsonl` (`sha256: b26d177d...ac2d6`) | CC BY-SA 4.0 derivative |
| 200-example benchmark | `data/benchmarks/belebele_multidoc_200_en_hi_mr.jsonl` (`sha256: bba17691...f682`) | CC BY-SA 4.0 derivative |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` (weights cached locally, NOT redistributed) | Upstream model license |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (tokenizer cached; weights download blocked — see §6) | Upstream model license |

### 200-Example Dataset Audit (`belebele_multidoc_200_manifest.json`)
- **Source agreement:** `900/900` items with exact answer-key equality across `eng_Latn`, `hin_Deva`, `mar_Deva`; `488` unique FLORES-200 passage links available.
- **Document independence & contamination:** `200/200` unique gold `document_id` links; **`0` gold-in-distractor contaminations**; `0` duplicate distractors per example.
- **Answer & position balance:** `A=53, B=53, C=50, D=44`; `early=67, middle=67, late=66`.
- **Distractor reuse (honest residual dependence):** `393` unique distractor links across `800` distractor slots (`mean_uses=2.036`, `max_uses=7`, `250` links reused `>1` time). Clustered resampling accounts for shared gold `document_id`, not cross-example distractor overlap.
- **Strict CLI validation:** `contextparity validate ... --languages en,hi,mr --strict-provenance --strict-weights` → `valid: true`, `errors: []`, `warnings: []`, `200/200 human_verified` per language.

---

## 2. Pinned `n=200` Tokenizer Audit (`Qwen/Qwen2.5-1.5B-Instruct@989aa7980e`)

Artifact: `results/real_qwen25_15b_v2/tokenizer_audit_n200.json` (`600` prompts).

| Language | Mean tokens | Median | P25–P75 | Min–Max | Mean ratio vs. EN (Min–Max) |
| --- | ---: | ---: | ---: | ---: | --- |
| English | 603.0 | 598.0 | 554.0–650.3 | 415–859 | 1.00× |
| Hindi | 2,529.3 | 2,479.5 | 2,295.8–2,722.0 | 1,716–3,507 | **4.20×** (3.45×–4.73×) |
| Marathi | 2,617.5 | 2,565.0 | 2,409.8–2,829.8 | 1,737–3,715 | **4.34×** (3.63×–4.86×) |

- **Non-additivity:** **`600/600` (100%)** prompts non-additive (`+13` to `+17`, mean `+13.60`).
- **Budget audit:** `budget=589` → `173/200` empty matched contexts, `200/200` Cond B query cuts; `budget=1495` → `1/200` empty, `200/200` Cond B query cuts, Cond C gap `0.567`, Cond D `0.433` all 3 (`200/200 exact_proven`); `budget=2401` → `0/200` empty, `154/200` Cond B query cuts, Cond C gap `0.192`, Cond D `0.808`; `budget=2742` → `0/200` empty, `62/200` Cond B query cuts, Cond C gap `0.071`, Cond D `0.929`. Zero feasible budget violations.

---

## 3. Controlled MPS Evaluation (`Qwen/Qwen2.5-0.5B-Instruct@7ae557604a`, `n=60`)

Artifact: `results/real_qwen25_05b_controls/qwen05b_controlled_eval.json` (offline MPS `float16`, exact `token_ids` via `generate_from_token_ids`, `do_sample=False`, `max_new_tokens=8`, `ctx_limit=32768`, 0 overflows).

| Condition | EN / HI / MR accuracy | Evidence ret. EN / HI / MR | `mv` EN / HI / MR | `INVALID` EN / HI / MR | Gap `en-hi` / `en-mr` |
| --- | --- | --- | --- | --- | --- |
| `no_context` | `0.300 / 0.250 / 0.267` | `0.00 / 0.00 / 0.00` | `0 / 0 / 0` | `0 / 0 / 8` | `+0.050 / +0.033` |
| `gold_passage` | `0.467 / 0.200 / 0.333` | `1.00 / 1.00 / 1.00` | `0 / 0 / 0` | `0 / 0 / 0` | `+0.267 / +0.133` |
| `full_context` (A) | `0.500 / 0.217 / 0.350` | `1.00 / 1.00 / 1.00` | `0 / 0 / 0` | `0 / 0 / 0` | `+0.283 / +0.150` |
| `conv_trunc_1495` (B) | `0.500 / 0.000 / 0.000` | `1.00 / 0.53 / 0.52` | `0 / 60 / 60` | `0 / 60 / 60` | `+0.500 / +0.500` |
| `mand_pres_1495` (C) | `0.500 / 0.150 / 0.283` | `1.00 / 0.47 / 0.45` | `0 / 0 / 0` | `0 / 0 / 0` | `+0.350 / +0.217` |
| `matched_1495` (D) | **`0.250 / 0.150 / 0.283`** | **`0.45 / 0.45 / 0.45`** | `0 / 0 / 0` | `0 / 0 / 0` | `+0.100 / -0.033` |
| `conv_trunc_2401` (B) | `0.500 / 0.100 / 0.083` | `1.00 / 0.90 / 0.87` | `0 / 30 / 44` | `0 / 30 / 44` | `+0.400 / +0.417` |
| `mand_pres_2401` (C) | `0.500 / 0.200 / 0.317` | `1.00 / 0.87 / 0.78` | `0 / 0 / 0` | `0 / 0 / 0` | `+0.300 / +0.183` |
| `matched_2401` (D) | `0.383 / 0.183 / 0.317` | `0.78 / 0.78 / 0.78` | `0 / 0 / 0` | `0 / 0 / 0` | `+0.200 / +0.067` |

### Root-Cause Findings (No Hype, No Misattribution)

1. **Hindi answer collapse is an inherent 0.5B model bias, NOT caused by ContextParity:** Even in `no_context` (`D=49/60`), `gold_passage` (`D=53/60`, accuracy `0.200` < 25% chance), and `full_context` (`D=52/60`), `Qwen2.5-0.5B-Instruct` overwhelmingly predicts `"D"`. Under `mand_pres_1495` and `matched_1495` it hit `D=60/60`. Marathi predicted **`"C"` zero times (`0/60`) across every condition**.
2. **`INVALID` outputs match query truncation 1-to-1:** `conv_trunc_1495` had `mv=60/60` and `INVALID=60/60` in both HI and MR; `conv_trunc_2401` had `mv=30, INVALID=30` (HI) and `mv=44, INVALID=44` (MR). Conditions C and D had `0/60 INVALID` everywhere.
3. **Why gaps shrank in `C → D` at `budget=1495`:** Holm-adjusted gap reductions (`en-hi`: `0.350 → 0.100`, `+0.250`, CI `[0.117, 0.383]`, `p_adj=0.0075`; `en-mr`: `0.217 → -0.033`, `+0.250`, CI `[0.117, 0.383]`, `p_adj=0.0075`) occurred **solely because English accuracy dropped `-0.250` (`0.500 → 0.250`, McNemar `p=0.0015`, `p_adj=0.0149`)** when down-matched from `1.00` to `0.45` evidence—shifting back toward `no_context` guessing (`A=29, B=3, C=4, D=24` vs `no_context A=34, D=26`). Hindi (`+0.000`, `p_adj=1.0000`) and Marathi (`+0.000`, `p_adj=1.0000`) did not change. **This must NEVER be described as improved accuracy or fairness.**
4. **High-budget null result:** At `budget=2401`, `C → D` gap changes were **not statistically significant** (`en-hi p_adj=0.1479`, `en-mr p_adj=0.1266`).

---

## 4. `_ExactVerifier` Memory Optimization (Before vs. After)

Refactored `_ExactVerifier` in `src/contextparity/matching.py` to cache only `dict[str, int]` counts via `count_prompt_tokens()` (sharing the exact canonical message/chat-template code path with `build_prompt()`), materializing full `FormattedPrompt` objects only for the mandatory baseline and winning subset.

Artifacts: `results/algorithm_scaling_qwen25.json` (before) vs `results/algorithm_scaling_qwen25_after.json` (after). Identical `objective_value`, `verification_calls`, and `exact_proven` status on every row.

| `k` | Strategy | Calls | Runtime ms (before → after) | `tracemalloc` MiB (before → after) | Reduction | Process `ru_maxrss` |
| ---: | --- | ---: | --- | --- | ---: | ---: |
| 6 | `exact_subset` | 87 | `161.00 → 122.08` | `7.52 → 0.32` | **23.7×** | `424.8 MiB` |
| 8 | `exact_subset` | 216 | `478.04 → 369.51` | `23.97 → 0.44` | **54.5×** | `425.3 MiB` |
| 8 | `exhaustive` | 216 | `492.80 → 367.05` | `23.95 → 0.44` | **54.5×** | `425.3 MiB` |
| 10 | `shared_prefix` | 24 | `60.38 → 49.36` | `2.96 → 0.37` | **8.0×** | `425.7 MiB` |
| 10 | `greedy_weighted` | 60 | `80.46 → 64.21` | `3.68 → 0.44` | **8.4×** | `425.7 MiB` |
| **10** | **`exact_subset`** | **678** | **`1,607.70 → 1,235.51` (−23.1%)** | **`80.07 → 0.60`** | **134.3×** | **`426.0 MiB`** |

---

## 5. Verification Summary

- **`ruff check src tests scripts`**: `All checks passed!`
- **`mypy src/contextparity` (strict)**: `Success: no issues found in 12 source files`
- **`pytest -v`**: **`47 passed in 2.43s`** (includes new `test_final_regressions.py` with 60-example arbitrary non-monotonic 16-subset table property test verifying `exhaustive`, `exact_subset`, and `shared_prefix`, count-vs-build parity on real Qwen2.5 tokenizer, Devanagari conjunct repeated-span ambiguity, and MCQ parser edge cases).
- **Clean-venv wheel install:** Built `dist/contextparity-0.2.0-py3-none-any.whl`, installed into fresh `/tmp/cp_clean_venv`, ran `contextparity validate data/benchmarks/belebele_multidoc_200_en_hi_mr.jsonl --languages en,hi,mr --strict-provenance --strict-weights` → `valid: true`, removed temp venv.

---

## 6. Exact Blockers & Remaining Limitations

1. **`Qwen/Qwen2.5-1.5B-Instruct` weights download blocked:** Unauthenticated download of the 3.09 GB `model.safetensors` shard failed twice (Xet CAS `HTTP 500 Internal Server Error` on `us.aws.cdn.hf.co`, then HTTPS `ReadTimeout` / `peer closed connection` under `HF_HUB_DISABLE_XET=1`). The pinned `n=200` tokenizer audit succeeded; inference ran on the locally cached `Qwen/Qwen2.5-0.5B-Instruct`.
2. **Gemma / Llama models gated:** `google/gemma-2-2b-it` and `meta-llama/Llama-3.2-1B-Instruct` require `HF_TOKEN` and license acceptance.
3. **Distractor reuse:** `250/393` distractor passage links were reused across examples in the 200-example set (`max_uses=7`).
4. **No remote CI run:** Repository is local only; no remote push authorized.
