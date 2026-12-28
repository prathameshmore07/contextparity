"""Controlled Qwen2.5-1.5B-Instruct experiment with no-context & gold-passage controls.

Evaluates on the pinned 200-example facebook/belebele EN/HI/MR benchmark:
- Full n=200 tokenizer & A/B/C/D budget audit (pinned revision).
- Controlled Apple Silicon MPS evaluation on n_eval examples (balanced early/middle/late):
    - no_context        : instruction + query only (measures model prior & option bias)
    - gold_passage      : instruction + gold evidence passage only + query (competence ceiling)
    - full_context (A)  : all 5 passages, uncapped
    - conv_trunc   (B)  : right truncation to budget
    - mand_pres    (C)  : mandatory-preserving independent packing to budget
    - matched      (D)  : ContextParity shared_prefix matching to budget

Reports accuracy, option-letter distribution (A/B/C/D/INVALID), retention,
evidence retention, empty-context counts, gaps, direct gap-change tests with
clustered bootstrap CIs + Holm-Bonferroni adjustment.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from contextparity.dataset import load_dataset
from contextparity.evaluation import run_budget_audit
from contextparity.inference import HuggingFaceCausalLMRunner
from contextparity.matching import match_context
from contextparity.schemas import RenderConfig
from contextparity.stats import (
    clopper_pearson_ci,
    gap_change_test,
    holm_bonferroni_adjust,
    mcnemar_test,
    paired_bootstrap_diff_ci,
    wilson_ci,
)
from contextparity.tokenization import HuggingFaceTokenizerAdapter, build_prompt
from contextparity.truncation import (
    simulate_example_truncation,
    simulate_mandatory_preserving_example,
)
from contextparity.utils import content_sha256, set_seed, write_json

_CHOICE_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
PINNED_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PINNED_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def extract_mcq_choice(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return "INVALID"
    first = cleaned[0].upper()
    if first in ("A", "B", "C", "D") and (
        len(cleaned) == 1 or cleaned[1] in (" ", ".", ":", ")", "\n", ",", "।")
    ):
        return first
    m = _CHOICE_RE.search(cleaned)
    return m.group(1).upper() if m else "INVALID"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/benchmarks/belebele_multidoc_200_en_hi_mr.jsonl")
    parser.add_argument("--model", default=PINNED_MODEL)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--n-eval", type=int, default=60)
    parser.add_argument("--budgets", default="1495,2401")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="results/real_qwen25_15b_v2")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = load_dataset(args.dataset)
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    langs = ("en", "hi", "mr")
    cfg = RenderConfig(use_chat_template=True, add_generation_prompt=True)

    tok = HuggingFaceTokenizerAdapter(args.model, revision=args.revision)
    # 1. Full n=200 tokenizer length & non-additivity audit.
    tok_counts: dict[str, list[int]] = {lang: [] for lang in langs}
    ratios: dict[str, list[float]] = {"hi": [], "mr": []}
    for ex in examples:
        c = {
            lang: build_prompt(ex.languages[lang], tok, render_config=cfg).token_count
            for lang in langs
        }
        for lang in langs:
            tok_counts[lang].append(c[lang])
        ratios["hi"].append(c["hi"] / max(1, c["en"]))
        ratios["mr"].append(c["mr"] / max(1, c["en"]))

    audits = []
    for b in [589, *budgets, 2742]:
        a = run_budget_audit(
            examples,
            tok,
            budget=b,
            languages=langs,
            truncation_strategy="right",
            matching_strategy="shared_prefix",
            render_config=cfg,
            seed=args.seed,
        )
        audits.append(
            {
                "budget": b,
                "tokenization_diagnostics": a["tokenization_diagnostics"],
                "conventional_truncation": a["conventional_truncation"]["summary"],
                "mandatory_preserving_truncation": a["mandatory_preserving_truncation"]["summary"],
                "matched_context": {
                    **a["matched_context"]["summary"],
                    "infeasible_count": a["matched_context"]["infeasible_count"],
                    "empty_context_count": a["matched_context"]["empty_context_count"],
                    "optimality_status_counts": a["matched_context"]["optimality_status_counts"],
                    "feasible_budget_violations": a["matched_context"][
                        "feasible_budget_violations"
                    ],
                    "runtime_ms": a["matched_context"]["runtime_ms"],
                    "tracemalloc_peak_bytes": a["matched_context"]["peak_memory_bytes"],
                },
            }
        )

    write_json(
        out_dir / "tokenizer_audit_n200.json",
        {
            "model": args.model,
            "revision": args.revision,
            "dataset": args.dataset,
            "dataset_sha256": content_sha256([ex.model_dump(mode="json") for ex in examples]),
            "n_examples": len(examples),
            "token_stats": {
                lang: {
                    "mean": float(np.mean(tok_counts[lang])),
                    "median": float(np.median(tok_counts[lang])),
                    "p25": float(np.quantile(tok_counts[lang], 0.25)),
                    "p75": float(np.quantile(tok_counts[lang], 0.75)),
                    "min": int(min(tok_counts[lang])),
                    "max": int(max(tok_counts[lang])),
                }
                for lang in langs
            },
            "expansion_ratio_vs_en": {
                lang: {
                    "mean": float(np.mean(ratios[lang])),
                    "median": float(np.median(ratios[lang])),
                    "min": float(min(ratios[lang])),
                    "max": float(max(ratios[lang])),
                }
                for lang in ("hi", "mr")
            },
            "budget_audits": audits,
        },
    )
    print(f"Saved n={len(examples)} tokenizer audit for {args.model}@{args.revision[:10]}")
    if args.audit_only:
        return 0

    eval_ex = examples[: min(args.n_eval, len(examples))]
    runner = HuggingFaceCausalLMRunner(args.model, revision=args.revision, device=args.device)
    print(
        f"Loaded {runner.name} (rev={runner.revision}) on device={runner.device}, "
        f"ctx_limit={runner.effective_context_limit}"
    )

    records: dict[tuple[str, str, str], dict[str, Any]] = {}

    def run_item(
        ex: Any,
        cond_key: str,
        lang: str,
        token_ids: tuple[int, ...],
        attention_mask: tuple[int, ...],
        retention: float,
        ev_ret: float | None,
        empty_ctx: bool,
        mand_ok: bool,
    ) -> None:
        t0 = time.perf_counter()
        raw = runner.generate_from_token_ids(
            token_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens,
        )
        lat = (time.perf_counter() - t0) * 1000.0
        parsed = extract_mcq_choice(raw)
        ref = str(ex.languages[lang].reference_answer).upper()
        corr = parsed == ref
        records[(cond_key, lang, ex.example_id)] = {
            "example_id": ex.example_id,
            "document_id": ex.document_id,
            "condition": cond_key,
            "language": lang,
            "prompt_tokens": len(token_ids),
            "raw_output": raw,
            "parsed_choice": parsed,
            "reference": ref,
            "correct": corr,
            "retention": retention,
            "evidence_retention": ev_ret,
            "empty_context": empty_ctx,
            "mandatory_ok": mand_ok,
            "latency_ms": round(lat, 2),
        }

    # Baseline competence & option-bias controls (run once).
    t_start = time.perf_counter()
    for idx, ex in enumerate(eval_ex):
        ev_set = set(ex.evidence_section_ids)
        for lang in langs:
            var = ex.languages[lang]
            fp_no = build_prompt(
                var, tok, selected_section_ids={"inst", "query"}, render_config=cfg
            )
            run_item(
                ex, "no_context", lang, fp_no.token_ids, fp_no.attention_mask, 0.0, 0.0, True, True
            )

            fp_gold = build_prompt(
                var, tok, selected_section_ids={"inst", "query"} | ev_set, render_config=cfg
            )
            run_item(
                ex,
                "gold_passage",
                lang,
                fp_gold.token_ids,
                fp_gold.attention_mask,
                0.2,
                1.0,
                False,
                True,
            )

            fp_full = build_prompt(var, tok, render_config=cfg)
            run_item(
                ex,
                "full_context",
                lang,
                fp_full.token_ids,
                fp_full.attention_mask,
                1.0,
                1.0,
                False,
                True,
            )
        if (idx + 1) % 20 == 0:
            print(f"  controls {idx + 1}/{len(eval_ex)} ({time.perf_counter() - t_start:.1f}s)")

    # Fixed-budget conditions B, C, D.
    for b in budgets:
        tb = time.perf_counter()
        for idx, ex in enumerate(eval_ex):
            tr_b = simulate_example_truncation(
                ex, tok, b, strategy="right", languages=langs, render_config=cfg
            )
            tr_c = simulate_mandatory_preserving_example(
                ex, tok, b, languages=langs, render_config=cfg
            )
            m_d = match_context(
                ex, tok, b, strategy="shared_prefix", languages=langs, render_config=cfg
            )
            for lang in langs:
                rb = tr_b[lang]
                run_item(
                    ex,
                    f"conv_trunc_{b}",
                    lang,
                    rb.token_ids,
                    rb.attention_mask,
                    rb.information_retention_ratio,
                    rb.answer_evidence_retention,
                    rb.empty_context_retained,
                    len(rb.mandatory_missing_ids) == 0,
                )
                rc = tr_c[lang]
                run_item(
                    ex,
                    f"mand_pres_{b}",
                    lang,
                    rc.token_ids,
                    rc.attention_mask,
                    rc.information_retention_ratio,
                    rc.answer_evidence_retention,
                    rc.empty_context_retained,
                    len(rc.mandatory_missing_ids) == 0,
                )
                fp_d = m_d.rendered_prompts[lang]
                run_item(
                    ex,
                    f"matched_{b}",
                    lang,
                    fp_d.token_ids,
                    fp_d.attention_mask,
                    m_d.information_retention_ratio,
                    m_d.answer_evidence_retention,
                    m_d.empty_context_retained,
                    m_d.feasible,
                )
            if (idx + 1) % 20 == 0:
                print(f"  budget={b} {idx + 1}/{len(eval_ex)} ({time.perf_counter() - tb:.1f}s)")

    # Summarize every condition cleanly.
    all_conds = ["no_context", "gold_passage", "full_context"]
    for b in budgets:
        all_conds.extend([f"conv_trunc_{b}", f"mand_pres_{b}", f"matched_{b}"])

    cond_summaries: dict[str, Any] = {}
    for ck in all_conds:
        block: dict[str, Any] = {}
        for lang in langs:
            rows = [records[(ck, lang, ex.example_id)] for ex in eval_ex]
            corr = [bool(r["correct"]) for r in rows]
            k_ok = sum(corr)
            choices = dict(sorted(Counter(r["parsed_choice"] for r in rows).items()))
            block[lang] = {
                "n": len(rows),
                "accuracy_wilson_ci": wilson_ci(k_ok, len(rows)).model_dump(),
                "accuracy_exact_ci": clopper_pearson_ci(k_ok, len(rows)).model_dump(),
                "mean_retention": float(np.mean([r["retention"] for r in rows])),
                "mean_evidence_retention": float(np.mean([r["evidence_retention"] for r in rows])),
                "empty_context_count": sum(1 for r in rows if r["empty_context"]),
                "mandatory_violations": sum(1 for r in rows if not r["mandatory_ok"]),
                "invalid_outputs": choices.get("INVALID", 0),
                "choice_distribution": choices,
            }
        # Gaps vs EN
        gaps: dict[str, Any] = {}
        for tgt in ("hi", "mr"):
            rv = [float(records[(ck, "en", ex.example_id)]["correct"]) for ex in eval_ex]
            tv = [float(records[(ck, tgt, ex.example_id)]["correct"]) for ex in eval_ex]
            cids = [str(ex.document_id) for ex in eval_ex]
            gaps[f"en-{tgt}"] = paired_bootstrap_diff_ci(
                rv, tv, cluster_ids=cids, seed=args.seed
            ).model_dump()
        cond_summaries[ck] = {"languages": block, "gaps": gaps}

    # Direct gap-change tests (B->D and C->D) + McNemar per language with Holm adjustment.
    gap_tests: dict[str, Any] = {}
    mcnemar_tests: dict[str, Any] = {}
    gap_keys: list[str] = []
    gap_ps: list[float] = []
    mc_keys: list[str] = []
    mc_ps: list[float] = []

    for b in budgets:
        for base in (f"conv_trunc_{b}", f"mand_pres_{b}"):
            dkey = f"matched_{b}"
            for lang in langs:
                bc = [bool(records[(base, lang, ex.example_id)]["correct"]) for ex in eval_ex]
                dc = [bool(records[(dkey, lang, ex.example_id)]["correct"]) for ex in eval_ex]
                mt = mcnemar_test(dc, bc)
                mk = f"{lang}:{dkey}_vs_{base}"
                mcnemar_tests[mk] = mt.model_dump()
                mc_keys.append(mk)
                mc_ps.append(mt.p_value)

            for tgt in ("hi", "mr"):
                rb = [bool(records[(base, "en", ex.example_id)]["correct"]) for ex in eval_ex]
                tb = [bool(records[(base, tgt, ex.example_id)]["correct"]) for ex in eval_ex]
                rd = [bool(records[(dkey, "en", ex.example_id)]["correct"]) for ex in eval_ex]
                td = [bool(records[(dkey, tgt, ex.example_id)]["correct"]) for ex in eval_ex]
                cids = [str(ex.document_id) for ex in eval_ex]
                gt = gap_change_test(rb, tb, rd, td, cluster_ids=cids, seed=args.seed)
                gk = f"en-{tgt}:{base}_to_{dkey}"
                gap_tests[gk] = gt
                gap_keys.append(gk)
                gap_ps.append(float(gt["permutation_test"]["p_value"]))

    for k, ap in zip(gap_keys, holm_bonferroni_adjust(gap_ps), strict=True):
        gap_tests[k]["permutation_test"]["adjusted_p_value"] = ap
    for k, ap in zip(mc_keys, holm_bonferroni_adjust(mc_ps), strict=True):
        mcnemar_tests[k]["adjusted_p_value"] = ap

    out_file = write_json(
        out_dir / "qwen15b_controlled_eval.json",
        {
            "model": args.model,
            "model_revision": args.revision,
            "tokenizer_revision": tok.revision,
            "device": runner.device,
            "effective_context_limit": runner.effective_context_limit,
            "max_new_tokens": args.max_new_tokens,
            "n_eval": len(eval_ex),
            "budgets": budgets,
            "seed": args.seed,
            "dataset": args.dataset,
            "dataset_sha256": content_sha256([ex.model_dump(mode="json") for ex in eval_ex]),
            "condition_summaries": cond_summaries,
            "gap_change_tests": gap_tests,
            "mcnemar_tests": mcnemar_tests,
            "predictions": list(records.values()),
        },
    )
    print(f"COMPLETED controlled Qwen2.5-1.5B eval -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
