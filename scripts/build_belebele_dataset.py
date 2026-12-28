"""Build a reproducible EN/HI/MR aligned multi-passage benchmark from facebook/belebele.

Source dataset:
    facebook/belebele (CC-BY-SA-4.0), Bandarkar et al. (2023/ACL 2024).
    Human-translated FLORES-200 passages, questions, and 4-way MCQ answers across
    eng_Latn, hin_Deva, and mar_Deva.

Construction protocol (documented honestly):
    Each evaluation example pairs ONE target Belebele question/passage with
    (num_passages - 1) aligned distractor passages sampled deterministically from
    DIFFERENT Belebele links (guaranteeing identical distractor alignment across
    EN, HI, and MR). Gold passage position cycles across early / middle / late.
    The short prompt instruction wrapper is authored by ContextParity and labeled
    explicitly in metadata.

Usage:
    python scripts/build_belebele_dataset.py --n-examples 60 --num-passages 5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

from datasets import load_dataset as hf_load_dataset

from contextparity.utils import content_sha256, write_json, write_jsonl

LABELS = ("A", "B", "C", "D")

INSTRUCTIONS = {
    "en": (
        "Read the passages below and answer the multiple-choice question. "
        "Respond with ONLY a single letter: A, B, C, or D."
    ),
    "hi": ("नीचे दिए गए गद्यांश पढ़ें और बहुविकल्पीय प्रश्न का उत्तर दें। केवल एक अक्षर में उत्तर दें: A, B, C, या D।"),
    "mr": (
        "खालील उतारे वाचा आणि बहुपर्यायी प्रश्नाचे उत्तर द्या. फक्त एका अक्षरात उत्तर द्या: A, B, C, किंवा D."
    ),
}

LANG_CONFIGS = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "mr": "mar_Deva",
}


def _format_mcq_query(row: dict[str, Any], lang: str) -> str:
    q_label = {"en": "Question", "hi": "प्रश्न", "mr": "प्रश्न"}[lang]
    return (
        f"{q_label}: {row['question']}\n"
        f"A. {row['mc_answer1']}\n"
        f"B. {row['mc_answer2']}\n"
        f"C. {row['mc_answer3']}\n"
        f"D. {row['mc_answer4']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build aligned multi-passage EN/HI/MR dataset from facebook/belebele."
    )
    parser.add_argument("--n-examples", type=int, default=60)
    parser.add_argument("--num-passages", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--revision",
        default="c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
        help="Pinned Hugging Face dataset revision commit SHA.",
    )
    parser.add_argument(
        "--output",
        default="data/benchmarks/belebele_multidoc_en_hi_mr.jsonl",
    )
    parser.add_argument(
        "--manifest",
        default="data/benchmarks/belebele_multidoc_manifest.json",
    )
    args = parser.parse_args()

    if args.num_passages < 2:
        raise ValueError("--num-passages must be >= 2.")

    rng = random.Random(args.seed)

    # Load all three language splits from Hugging Face.
    raw_by_lang: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    passages_by_link: dict[str, dict[str, str]] = {"en": {}, "hi": {}, "mr": {}}

    dataset_revision: str | None = None
    for lang, cfg in LANG_CONFIGS.items():
        ds = hf_load_dataset("facebook/belebele", cfg, split="test", revision=args.revision)
        if dataset_revision is None:
            dataset_revision = args.revision
        idx_map: dict[tuple[str, int], dict[str, Any]] = {}
        for row in ds:
            key = (str(row["link"]), int(row["question_number"]))
            idx_map[key] = dict(row)
            passages_by_link[lang][str(row["link"])] = str(row["flores_passage"])
        raw_by_lang[lang] = idx_map

    common_keys = sorted(
        set(raw_by_lang["en"].keys())
        & set(raw_by_lang["hi"].keys())
        & set(raw_by_lang["mr"].keys())
    )
    all_links = sorted(
        set(passages_by_link["en"].keys())
        & set(passages_by_link["hi"].keys())
        & set(passages_by_link["mr"].keys())
    )

    # Verify exact answer-key agreement across languages before selecting.
    verified_keys = [
        k
        for k in common_keys
        if str(raw_by_lang["en"][k]["correct_answer_num"])
        == str(raw_by_lang["hi"][k]["correct_answer_num"])
        == str(raw_by_lang["mr"][k]["correct_answer_num"])
        and str(raw_by_lang["en"][k]["correct_answer_num"]) in {"1", "2", "3", "4"}
    ]

    # Sample one question per distinct passage link first for maximum cluster diversity.
    by_link: dict[str, list[tuple[str, int]]] = {}
    for k in verified_keys:
        by_link.setdefault(k[0], []).append(k)
    unique_links = sorted(by_link.keys())
    rng.shuffle(unique_links)

    selected_keys: list[tuple[str, int]] = []
    # First pass: 1 question per unique link; second pass if more requested.
    for lnk in unique_links:
        if len(selected_keys) >= args.n_examples:
            break
        q_choices = by_link[lnk]
        selected_keys.append(q_choices[0])
    if len(selected_keys) < args.n_examples:
        remaining = [k for k in verified_keys if k not in set(selected_keys)]
        rng.shuffle(remaining)
        selected_keys.extend(remaining[: args.n_examples - len(selected_keys)])

    # Position rotation: early (0), middle (num_passages//2), late (num_passages-1).
    positions = [0, args.num_passages // 2, args.num_passages - 1]
    position_names = {0: "early", args.num_passages // 2: "middle", args.num_passages - 1: "late"}

    examples: list[dict[str, Any]] = []
    for i, key in enumerate(selected_keys):
        gold_link, q_num = key
        gold_pos = positions[i % len(positions)]
        distractor_pool = [lnk for lnk in all_links if lnk != gold_link]
        distractors = rng.sample(distractor_pool, args.num_passages - 1)

        slot_links: list[str] = []
        d_iter = iter(distractors)
        for slot in range(args.num_passages):
            if slot == gold_pos:
                slot_links.append(gold_link)
            else:
                slot_links.append(next(d_iter))

        gold_num = int(raw_by_lang["en"][key]["correct_answer_num"])
        gold_letter = LABELS[gold_num - 1]

        lang_payload: dict[str, Any] = {}
        for lang in ("en", "hi", "mr"):
            row = raw_by_lang[lang][key]
            sections: list[dict[str, Any]] = [
                {
                    "section_id": "inst",
                    "role": "instruction",
                    "text": INSTRUCTIONS[lang],
                    "required": True,
                    "weight": 1.0,
                    "order": 0,
                }
            ]
            for slot, lnk in enumerate(slot_links):
                sections.append(
                    {
                        "section_id": f"p{slot + 1}",
                        "role": "context",
                        "text": f"[{slot + 1}] {passages_by_link[lang][lnk]}",
                        "required": False,
                        "weight": 1.0,
                        "order": slot + 1,
                    }
                )
            sections.append(
                {
                    "section_id": "query",
                    "role": "query",
                    "text": _format_mcq_query(row, lang),
                    "required": True,
                    "weight": 1.0,
                    "order": args.num_passages + 1,
                }
            )
            lang_payload[lang] = {
                "language": lang,
                "sections": sections,
                "reference_answer": gold_letter,
                "provenance": "human_verified",
                "notes": (
                    f"Passage/question/options from facebook/belebele ({LANG_CONFIGS[lang]}, "
                    "cc-by-sa-4.0). Short instruction wrapper authored by ContextParity."
                ),
            }

        examples.append(
            {
                "example_id": f"belebele_{i + 1:03d}_q{q_num}",
                "domain": "reading_comprehension",
                "document_id": gold_link,
                "evidence_section_ids": [f"p{gold_pos + 1}"],
                "metadata": {
                    "source_dataset": "facebook/belebele",
                    "source_license": "cc-by-sa-4.0",
                    "gold_link": gold_link,
                    "question_number": q_num,
                    "gold_position": position_names[gold_pos],
                    "gold_section_id": f"p{gold_pos + 1}",
                    "distractor_links": distractors,
                },
                "languages": lang_payload,
            }
        )

    # Contamination & distractor-reuse audit.
    contamination_hits = 0
    distractor_counts: dict[str, int] = {}
    answer_counts: dict[str, int] = {lbl: 0 for lbl in LABELS}
    for e in examples:
        g = e["metadata"]["gold_link"]
        ans = e["languages"]["en"]["reference_answer"]
        answer_counts[ans] = answer_counts.get(ans, 0) + 1
        d_links = e["metadata"]["distractor_links"]
        if g in d_links or len(d_links) != len(set(d_links)):
            contamination_hits += 1
        for d in d_links:
            distractor_counts[d] = distractor_counts.get(d, 0) + 1
    assert contamination_hits == 0, f"Detected {contamination_hits} gold/duplicate contaminations!"
    reuse_vals = list(distractor_counts.values())

    out_path = write_jsonl(args.output, examples)
    manifest = {
        "source_dataset": "facebook/belebele",
        "source_configs": LANG_CONFIGS,
        "source_license": "cc-by-sa-4.0",
        "source_revision": dataset_revision,
        "common_verified_items_available": len(verified_keys),
        "unique_passage_links_available": len(unique_links),
        "n_examples": len(examples),
        "num_passages_per_example": args.num_passages,
        "unique_document_ids_in_sample": len({e["document_id"] for e in examples}),
        "gold_distractor_contamination_count": contamination_hits,
        "answer_distribution": answer_counts,
        "distractor_reuse_stats": {
            "unique_distractor_links_used": len(distractor_counts),
            "mean_uses_per_distractor": round(sum(reuse_vals) / len(reuse_vals), 3),
            "max_uses_of_single_distractor": max(reuse_vals),
            "links_reused_more_than_once": sum(1 for v in reuse_vals if v > 1),
        },
        "position_distribution": {
            pos: sum(1 for e in examples if e["metadata"]["gold_position"] == pos)
            for pos in ("early", "middle", "late")
        },
        "seed": args.seed,
        "output_path": str(out_path),
        "dataset_sha256": content_sha256(examples),
        "limitations": [
            "Distractor stacking across independent FLORES-200 passages tests context "
            "retention under truncation rather than naturally cohesive long documents.",
            "Short instruction wrappers (3 sentences total) were authored by ContextParity "
            "and not professionally back-translated.",
            "Structural section alignment does not guarantee perfect semantic equivalence.",
        ],
    }
    manifest_path = write_json(args.manifest, manifest)
    print(
        json.dumps({"dataset": str(out_path), "manifest": str(manifest_path), **manifest}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
