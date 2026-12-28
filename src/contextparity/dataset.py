"""Multilingual aligned dataset loading, validation, and provenance auditing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from contextparity.schemas import (
    AlignedExample,
    DatasetValidationReport,
    LocalizedSection,
    WeightPolicy,
)
from contextparity.utils import read_json, read_jsonl, write_jsonl

UNVERIFIED_PROVENANCE: frozenset[str] = frozenset({"unverified_mt", "unknown"})


def load_dataset(path: str | Path) -> list[AlignedExample]:
    """Load a list of :class:`AlignedExample` objects from JSONL or JSON."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        raw_rows = read_jsonl(p)
    elif p.suffix.lower() == ".json":
        payload = read_json(p)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array of examples in {p}.")
        raw_rows = payload
    else:
        raise ValueError(f"Unsupported dataset extension '{p.suffix}'. Use .jsonl or .json.")
    return [AlignedExample.model_validate(row) for row in raw_rows]


def save_dataset(examples: Sequence[AlignedExample], path: str | Path) -> Path:
    """Save aligned examples to a UTF-8 JSONL file."""
    rows = [ex.model_dump(mode="json") for ex in examples]
    return write_jsonl(path, rows)


def filter_languages(
    examples: Iterable[AlignedExample], languages: Sequence[str]
) -> list[AlignedExample]:
    """Return copies of examples containing only the requested languages.

    Raises ValueError if an example is missing any requested language.
    """
    lang_set = set(languages)
    filtered: list[AlignedExample] = []
    for ex in examples:
        missing = [lang for lang in languages if lang not in ex.languages]
        if missing:
            raise ValueError(f"Example '{ex.example_id}' is missing languages: {missing}")
        filtered.append(
            AlignedExample(
                example_id=ex.example_id,
                domain=ex.domain,
                document_id=ex.document_id,
                evidence_section_ids=ex.evidence_section_ids,
                languages={k: v for k, v in ex.languages.items() if k in lang_set},
                metadata=dict(ex.metadata),
            )
        )
    return filtered


def get_aligned_section_order(
    example: AlignedExample,
    languages: Sequence[str] | None = None,
    *,
    weight_policy: WeightPolicy = "error",
) -> list[LocalizedSection]:
    """Return canonical ordered sections validated across all requested languages.

    Validates that every language contains the exact same set of section IDs,
    consistent ``role`` and ``required`` flags, and handles differing weights
    explicitly according to ``weight_policy``:
    - ``"error"`` (default): raise ValueError on any weight disagreement.
    - ``"reference"``: use the first (reference) language's weight.
    - ``"mean"``: use the arithmetic mean weight across requested languages.
    """
    target_langs = list(languages) if languages is not None else sorted(example.languages.keys())
    if not target_langs:
        raise ValueError(f"Example '{example.example_id}' has no languages.")
    for lang in target_langs:
        if lang not in example.languages:
            raise ValueError(f"Example '{example.example_id}' missing language '{lang}'.")

    ref_lang = target_langs[0]
    ref_sections = example.languages[ref_lang].ordered_sections()
    ref_id_set = {s.section_id for s in ref_sections}
    ref_map = {s.section_id: s for s in ref_sections}

    weights_by_id: dict[str, list[float]] = {s.section_id: [s.weight] for s in ref_sections}

    for lang in target_langs[1:]:
        var = example.languages[lang]
        var_map = var.section_map()
        if set(var_map.keys()) != ref_id_set:
            missing = sorted(ref_id_set - set(var_map.keys()))
            extra = sorted(set(var_map.keys()) - ref_id_set)
            raise ValueError(
                f"Section alignment mismatch in '{example.example_id}' "
                f"between '{ref_lang}' and '{lang}': missing={missing}, extra={extra}"
            )
        for sid, ref_sec in ref_map.items():
            other_sec = var_map[sid]
            if other_sec.role != ref_sec.role:
                raise ValueError(
                    f"Role mismatch for section '{sid}' in '{example.example_id}': "
                    f"{ref_lang}={ref_sec.role}, {lang}={other_sec.role}"
                )
            if other_sec.required != ref_sec.required:
                raise ValueError(
                    f"Required flag mismatch for section '{sid}' in '{example.example_id}': "
                    f"{ref_lang}={ref_sec.required}, {lang}={other_sec.required}"
                )
            if abs(other_sec.weight - ref_sec.weight) > 1e-12 and weight_policy == "error":
                raise ValueError(
                    f"Weight mismatch for section '{sid}' in '{example.example_id}': "
                    f"{ref_lang}={ref_sec.weight}, {lang}={other_sec.weight}. "
                    "Pass weight_policy='reference' or weight_policy='mean' to override."
                )
            weights_by_id[sid].append(other_sec.weight)

    if weight_policy == "mean":
        return [
            LocalizedSection(
                section_id=s.section_id,
                role=s.role,
                text=s.text,
                required=s.required,
                weight=sum(weights_by_id[s.section_id]) / len(weights_by_id[s.section_id]),
                order=s.order,
            )
            for s in ref_sections
        ]
    return ref_sections


def validate_dataset(
    examples: Sequence[AlignedExample],
    *,
    required_languages: Sequence[str] | None = None,
    strict_provenance: bool = False,
    strict_weights: bool = False,
) -> DatasetValidationReport:
    """Validate cross-language structural alignment, ordering, weights, and provenance.

    Note: Structural validation cannot verify semantic equivalence between
    translations. Unverified machine translations emit warnings (or errors
    when ``strict_provenance=True``).
    """
    errors: list[str] = []
    warnings: list[str] = []
    misaligned: list[str] = []
    languages_seen: set[str] = set()
    provenance_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unverified_count = 0
    seen_example_ids: set[str] = set()

    for ex in examples:
        if ex.example_id in seen_example_ids:
            errors.append(f"Duplicate example_id '{ex.example_id}'.")
        seen_example_ids.add(ex.example_id)

        languages_seen.update(ex.languages.keys())
        langs_to_check = (
            list(required_languages) if required_languages is not None else sorted(ex.languages)
        )

        missing_langs = [lang for lang in langs_to_check if lang not in ex.languages]
        if missing_langs:
            errors.append(f"Example '{ex.example_id}' missing languages: {missing_langs}.")
            misaligned.append(ex.example_id)
            continue

        # Provenance checks
        for lang in langs_to_check:
            variant = ex.languages[lang]
            provenance_counts[lang][variant.provenance] += 1
            if variant.provenance in UNVERIFIED_PROVENANCE:
                unverified_count += 1
                msg = (
                    f"Example '{ex.example_id}' ({lang}) has provenance='{variant.provenance}'; "
                    "do not treat unverified translations as ground truth."
                )
                if strict_provenance:
                    errors.append(msg)
                else:
                    warnings.append(msg)

        # Structural alignment checks
        ref_lang = langs_to_check[0]
        ref_ordered = ex.languages[ref_lang].ordered_sections()
        ref_ids = [s.section_id for s in ref_ordered]
        ref_map = {s.section_id: s for s in ref_ordered}
        ex_misaligned = False

        if ex.evidence_section_ids:
            unknown_ev = sorted(set(ex.evidence_section_ids) - set(ref_ids))
            if unknown_ev:
                errors.append(
                    f"Example '{ex.example_id}' declares unknown evidence_section_ids: "
                    f"{unknown_ev}."
                )
                ex_misaligned = True

        for lang in langs_to_check[1:]:
            other_ordered = ex.languages[lang].ordered_sections()
            other_ids = [s.section_id for s in other_ordered]
            other_map = {s.section_id: s for s in other_ordered}

            if set(other_ids) != set(ref_ids):
                missing_ids = sorted(set(ref_ids) - set(other_ids))
                extra_ids = sorted(set(other_ids) - set(ref_ids))
                errors.append(
                    f"Example '{ex.example_id}': section mismatch between '{ref_lang}' and "
                    f"'{lang}' (missing={missing_ids}, extra={extra_ids})."
                )
                ex_misaligned = True
                continue

            if other_ids != ref_ids:
                warnings.append(
                    f"Example '{ex.example_id}': canonical section order differs between "
                    f"'{ref_lang}' ({ref_ids}) and '{lang}' ({other_ids})."
                )

            for sid, r_sec in ref_map.items():
                o_sec = other_map[sid]
                if r_sec.role != o_sec.role:
                    errors.append(
                        f"Example '{ex.example_id}' section '{sid}': role mismatch "
                        f"({ref_lang}={r_sec.role}, {lang}={o_sec.role})."
                    )
                    ex_misaligned = True
                if r_sec.required != o_sec.required:
                    errors.append(
                        f"Example '{ex.example_id}' section '{sid}': required flag mismatch "
                        f"({ref_lang}={r_sec.required}, {lang}={o_sec.required})."
                    )
                    ex_misaligned = True
                if abs(r_sec.weight - o_sec.weight) > 1e-12:
                    msg = (
                        f"Example '{ex.example_id}' section '{sid}': weight differs "
                        f"({ref_lang}={r_sec.weight}, {lang}={o_sec.weight})."
                    )
                    if strict_weights:
                        errors.append(msg)
                        ex_misaligned = True
                    else:
                        warnings.append(msg)

        if ex_misaligned:
            misaligned.append(ex.example_id)

    return DatasetValidationReport(
        num_examples=len(examples),
        languages_found=tuple(sorted(languages_seen)),
        valid=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
        provenance_counts={k: dict(v) for k, v in sorted(provenance_counts.items())},
        misaligned_example_ids=tuple(misaligned),
        unverified_translation_count=unverified_count,
    )
