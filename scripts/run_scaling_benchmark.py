"""Algorithm scalability benchmark across increasing section counts (k=2..10).

Compares shared_prefix, exact_subset, exhaustive, and greedy_weighted on a real
Hugging Face tokenizer (Qwen/Qwen2.5-0.5B-Instruct by default) using aligned
FLORES-200 / Belebele passages. Measures runtime, peak memory, verifier calls,
nodes visited, retention, optimality status, and optimality gaps vs exhaustive.
"""

from __future__ import annotations

import argparse
import json
import resource
from typing import Any

from contextparity.dataset import load_dataset
from contextparity.matching import match_context
from contextparity.schemas import (
    AlignedExample,
    LocalizedSection,
    LocalizedVariant,
    MatchingStrategy,
    RenderConfig,
)
from contextparity.tokenization import HuggingFaceTokenizerAdapter, build_prompt
from contextparity.utils import profile_block, write_json


def _build_k_section_example(base_examples: list[AlignedExample], k: int) -> AlignedExample:
    """Assemble one aligned EN/HI/MR example with exactly k context passages."""
    langs = ("en", "hi", "mr")
    passages: dict[str, list[str]] = {lang: [] for lang in langs}
    for ex in base_examples:
        for sec in ex.languages["en"].ordered_sections():
            if sec.role != "context":
                continue
            sid = sec.section_id
            for lang in langs:
                passages[lang].append(ex.languages[lang].section_map()[sid].text)
            if len(passages["en"]) >= k:
                break
        if len(passages["en"]) >= k:
            break

    variants: dict[str, LocalizedVariant] = {}
    for lang in langs:
        inst = next(
            s.text for s in base_examples[0].languages[lang].sections if s.role == "instruction"
        )
        query = next(s.text for s in base_examples[0].languages[lang].sections if s.role == "query")
        secs = [LocalizedSection(section_id="inst", role="instruction", text=inst, order=0)]
        for i in range(k):
            # Vary weights deterministically to exercise weighted optimization.
            w = float((i % 3) + 1)
            secs.append(
                LocalizedSection(
                    section_id=f"p{i + 1}",
                    role="context",
                    text=passages[lang][i],
                    weight=w,
                    order=i + 1,
                )
            )
        secs.append(LocalizedSection(section_id="query", role="query", text=query, order=k + 1))
        variants[lang] = LocalizedVariant(
            language=lang, sections=tuple(secs), provenance="human_verified"
        )
    return AlignedExample(example_id=f"scale_k{k}", languages=variants)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/benchmarks/belebele_multidoc_en_hi_mr.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--ks", default="2,4,6,8,10")
    parser.add_argument("--output", default="results/algorithm_scaling_qwen25.json")
    args = parser.parse_args()

    examples = load_dataset(args.dataset)
    tok = HuggingFaceTokenizerAdapter(args.model, hf_kwargs={"local_files_only": True})
    cfg = RenderConfig(use_chat_template=True, add_generation_prompt=True)
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]

    rows: list[dict[str, Any]] = []
    for k in ks:
        ex = _build_k_section_example(examples, k)
        # Set budget at 60% of the longest language's full prompt (tight, non-trivial regime).
        full_counts = {
            lang: build_prompt(ex.languages[lang], tok, render_config=cfg).token_count
            for lang in ("en", "hi", "mr")
        }
        mand_counts = {
            lang: build_prompt(
                ex.languages[lang],
                tok,
                selected_section_ids={"inst", "query"},
                render_config=cfg,
            ).token_count
            for lang in ("en", "hi", "mr")
        }
        max_full = max(full_counts.values())
        max_mand = max(mand_counts.values())
        budget = max_mand + int(0.55 * (max_full - max_mand))

        # Run exhaustive only up to k=8 to keep runtime snappy (2^8 = 256).
        strategies: list[MatchingStrategy] = (
            ["shared_prefix", "exact_subset", "greedy_weighted", "exhaustive"]
            if k <= 8
            else ["shared_prefix", "greedy_weighted", "exact_subset"]
        )
        ex_opt_obj: float | None = None
        per_strat: dict[str, Any] = {}
        for strat in strategies:
            with profile_block(track_memory=True) as prof:
                res = match_context(
                    ex,
                    tok,
                    budget,
                    strategy=strat,
                    languages=["en", "hi", "mr"],
                    render_config=cfg,
                    exhaustive_max_sections=8,
                    max_nodes=1200,
                    include_rendered_prompts=False,
                )
            if strat == "exhaustive":
                ex_opt_obj = res.objective_value
            per_strat[strat] = {
                "feasible": res.feasible,
                "optimality_status": res.optimality_status,
                "optimality_proven": res.optimality_proven,
                "objective_value": res.objective_value,
                "retention_ratio": res.information_retention_ratio,
                "selected_count": len(res.selected_section_ids) - len(res.mandatory_section_ids),
                "verification_calls": res.verification_calls,
                "nodes_visited": res.nodes_visited,
                "runtime_ms": round(prof.runtime_ms, 2),
                "tracemalloc_peak_bytes": prof.peak_memory_bytes,
                "process_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "feasible_budget_violations": len(res.budget_violations) if res.feasible else 0,
            }
        if ex_opt_obj is not None and ex_opt_obj > 0:
            for sdata in per_strat.values():
                sdata["optimality_gap"] = round(ex_opt_obj - sdata["objective_value"], 4)
        rows.append(
            {
                "k": k,
                "budget": budget,
                "full_counts": full_counts,
                "mandatory_counts": mand_counts,
                "strategies": per_strat,
            }
        )

    out_path = write_json(
        args.output,
        {
            "tokenizer": tok.name,
            "dataset": args.dataset,
            "ks": ks,
            "results": rows,
        },
    )
    print(json.dumps({"written_to": str(out_path), "ks": ks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
