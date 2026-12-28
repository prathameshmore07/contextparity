"""Pydantic data models and typed schemas for ContextParity.

All schemas validate structural invariants strictly. Note that structural
alignment (matching ``section_id`` across languages) does NOT guarantee
semantic equivalence, and translation provenance is tracked explicitly.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TranslationProvenance = Literal[
    "human_verified",
    "curated_parallel",
    "verified_mt",
    "unverified_mt",
    "synthetic_test",
    "unknown",
]

SectionRole = Literal[
    "instruction",
    "context",
    "query",
    "designated",
    "metadata",
]

MANDATORY_ROLES: frozenset[str] = frozenset({"instruction", "query", "designated"})

TruncationStrategy = Literal["right", "left", "middle_out", "head_tail"]

MatchingStrategy = Literal[
    "shared_prefix",
    "exact_subset",
    "exhaustive",
    "greedy_weighted",
]

WeightPolicy = Literal["error", "reference", "mean"]

OptimalityStatus = Literal[
    "exact_proven",
    "monotone_proven",
    "monotone_assumed",
    "bounded_search",
    "heuristic",
    "infeasible_proven",
    "mandatory_only_overflow",
    "unknown",
]

InfeasibilityStatus = Literal[
    "none",
    "proven_infeasible",
    "mandatory_only_overflow",
]

EvaluationCondition = Literal[
    "full_context",
    "conventional_truncation",
    "mandatory_preserving_truncation",
    "matched_context",
]


class ChatMessage(BaseModel):
    """A single chat message compatible with Hugging Face chat templates."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LocalizedSection(BaseModel):
    """An aligned unit of text within a single language variant.

    Sections sharing the same ``section_id`` across languages represent
    structurally aligned units. Structural alignment does not guarantee
    semantic equivalence.
    """

    model_config = ConfigDict(frozen=True)

    section_id: str = Field(..., min_length=1, description="Canonical cross-language section ID.")
    role: SectionRole = Field(..., description="Functional role of the section.")
    text: str = Field(..., description="Raw section text in the target language.")
    required: bool = Field(
        default=False,
        description=(
            "Whether this section must always be preserved (forced True for mandatory roles)."
        ),
    )
    weight: float = Field(
        default=1.0,
        gt=0.0,
        description="Positive importance weight used during matched-context optimization.",
    )
    order: int = Field(
        default=0,
        ge=0,
        description="Canonical 0-based position in the original document order.",
    )

    @model_validator(mode="after")
    def _enforce_mandatory_roles(self) -> LocalizedSection:
        if self.role in MANDATORY_ROLES and not self.required:
            object.__setattr__(self, "required", True)
        return self


class LocalizedVariant(BaseModel):
    """One language's realization of an aligned evaluation example."""

    model_config = ConfigDict(frozen=True)

    language: str = Field(..., min_length=2, description="BCP-47 language code (e.g., en, hi, mr).")
    sections: tuple[LocalizedSection, ...] = Field(
        ..., min_length=1, description="Ordered sequence of sections."
    )
    reference_answer: str | None = Field(
        default=None, description="Optional gold reference answer in this language."
    )
    provenance: TranslationProvenance = Field(
        default="unknown",
        description="Origin/verification status of this language variant.",
    )
    notes: str | None = Field(default=None, description="Optional curation or audit notes.")

    @model_validator(mode="after")
    def _validate_unique_section_ids(self) -> LocalizedVariant:
        seen: set[str] = set()
        for sec in self.sections:
            if sec.section_id in seen:
                raise ValueError(
                    f"Duplicate section_id '{sec.section_id}' in language '{self.language}'."
                )
            seen.add(sec.section_id)
        return self

    def ordered_sections(self) -> list[LocalizedSection]:
        """Return sections sorted by canonical document order."""
        return sorted(self.sections, key=lambda s: s.order)

    def section_map(self) -> dict[str, LocalizedSection]:
        """Return a mapping from section_id to LocalizedSection."""
        return {s.section_id: s for s in self.sections}


class AlignedExample(BaseModel):
    """A multilingual evaluation example with aligned sections across languages."""

    model_config = ConfigDict(frozen=True)

    example_id: str = Field(..., min_length=1)
    domain: str = Field(default="general")
    document_id: str | None = Field(
        default=None,
        description="Optional source document/cluster ID for clustered bootstrap resampling.",
    )
    evidence_section_ids: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional section IDs containing answer evidence. Used STRICTLY for post-hoc "
            "evaluation metrics; NEVER read by context-matching algorithms."
        ),
    )
    languages: dict[str, LocalizedVariant] = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_language_keys(self) -> AlignedExample:
        for key, variant in self.languages.items():
            if key != variant.language:
                raise ValueError(
                    f"Language dict key '{key}' does not match "
                    f"variant.language '{variant.language}'."
                )
        return self


class RenderConfig(BaseModel):
    """Controls how sections are formatted into prompts/chat messages."""

    model_config = ConfigDict(frozen=True)

    use_chat_template: bool = True
    add_special_tokens: bool = True
    add_generation_prompt: bool = True
    section_separator: str = "\n\n"
    include_system_instructions: bool = True
    instruction_header: str = ""
    context_header: str = ""
    query_header: str = ""
    designated_header: str = ""


class SectionSpan(BaseModel):
    """Character span of a rendered section inside the formatted prompt text."""

    model_config = ConfigDict(frozen=True)

    section_id: str
    role: SectionRole
    required: bool
    weight: float
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    ambiguous: bool = Field(
        default=False,
        description="True when identical section text occurred multiple times in the prompt.",
    )


class FormattedPrompt(BaseModel):
    """A fully formatted input string alongside exact token IDs and section spans."""

    model_config = ConfigDict(frozen=True)

    language: str
    messages: tuple[ChatMessage, ...]
    formatted_text: str
    token_count: int = Field(..., ge=0)
    used_chat_template: bool
    canonical_chat_template_ids: bool = Field(
        default=False,
        description="True if token_ids came directly from apply_chat_template(tokenize=True).",
    )
    system_role_folded: bool = Field(
        default=False,
        description="True if system instructions were folded into the user message.",
    )
    add_special_tokens: bool
    add_generation_prompt: bool
    spans_unambiguous: bool = True
    section_spans: tuple[SectionSpan, ...] = ()
    token_ids: tuple[int, ...] = ()
    attention_mask: tuple[int, ...] = ()
    tokenizer_revision: str | None = None


class AdditivityAudit(BaseModel):
    """Measures divergence between exact full-input token count and sum of parts."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    language: str
    exact_full_token_count: int = Field(..., ge=0)
    independent_section_sum: int = Field(..., ge=0)
    additivity_delta: int = Field(
        ...,
        description=(
            "exact_full_token_count - independent_section_sum. Non-zero means non-additive."
        ),
    )
    is_additive: bool
    per_section_independent_counts: dict[str, int]


class DatasetValidationReport(BaseModel):
    """Structural alignment and provenance validation summary for a dataset."""

    model_config = ConfigDict(frozen=True)

    num_examples: int
    languages_found: tuple[str, ...]
    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    provenance_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    misaligned_example_ids: tuple[str, ...] = ()
    unverified_translation_count: int = 0


class TruncationResult(BaseModel):
    """Outcome of applying a truncation or mandatory-preserving packing policy."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    language: str
    strategy: str
    budget: int = Field(..., ge=0)
    original_token_count: int = Field(..., ge=0)
    truncated_token_count: int = Field(..., ge=0)
    was_truncated: bool
    budget_violated: bool
    offset_mapping_exact: bool
    spans_unambiguous: bool = True
    retained_section_ids: tuple[str, ...]
    partial_section_ids: tuple[str, ...]
    dropped_section_ids: tuple[str, ...]
    mandatory_missing_ids: tuple[str, ...]
    section_char_coverage: dict[str, float]
    information_retention_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weighted fraction of optional aligned sections fully kept.",
    )
    partial_retention_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Weighted average character coverage of optional aligned sections.",
    )
    answer_evidence_retention: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of evidence_section_ids completely retained (if annotated).",
    )
    empty_context_retained: bool = False
    rendered_text: str
    token_ids: tuple[int, ...] = ()
    attention_mask: tuple[int, ...] = ()


class DiscrepancyReport(BaseModel):
    """Cross-language information-exposure discrepancy report for one example."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    budget: int
    strategy: str
    languages: tuple[str, ...]
    per_language_original_tokens: dict[str, int]
    per_language_final_tokens: dict[str, int]
    per_language_retention: dict[str, float]
    per_language_retained_sections: dict[str, tuple[str, ...]]
    common_retained_sections: tuple[str, ...]
    union_retained_sections: tuple[str, ...]
    asymmetric_sections: dict[str, tuple[str, ...]]
    pairwise_jaccard: dict[str, float | None]
    retention_gap: float = Field(..., ge=0.0, le=1.0)
    exposure_parity_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "|intersection| / |union| of retained optional sections. None when both sets "
            "are empty (to avoid reporting empty context as parity 1.0)."
        ),
    )
    both_empty: bool = False
    mandatory_violations: dict[str, tuple[str, ...]]
    budget_violations: dict[str, int]
    is_consistent: bool


class MatchResult(BaseModel):
    """Outcome of constrained cross-language context matching for one example."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    strategy: MatchingStrategy
    weight_policy: WeightPolicy = "error"
    budget: int = Field(..., ge=0)
    languages: tuple[str, ...]
    feasible: bool
    optimality_proven: bool = Field(
        default=False,
        description=(
            "True ONLY when optimality is mathematically proven (exact_proven or "
            "monotone_proven on a guaranteed-monotone tokenizer)."
        ),
    )
    optimality_status: OptimalityStatus = "unknown"
    infeasibility_status: InfeasibilityStatus = "none"
    infeasibility_reason: str | None = None
    infeasible_languages: tuple[str, ...] = ()
    mandatory_section_ids: tuple[str, ...]
    selected_section_ids: tuple[str, ...]
    dropped_section_ids: tuple[str, ...]
    empty_context_retained: bool = False
    per_language_mandatory_only_tokens: dict[str, int]
    per_language_token_counts: dict[str, int]
    per_language_budget_slack: dict[str, int]
    objective_value: float = Field(..., ge=0.0)
    total_optional_weight: float = Field(..., ge=0.0)
    information_retention_ratio: float = Field(..., ge=0.0, le=1.0)
    answer_evidence_retention: float | None = Field(default=None, ge=0.0, le=1.0)
    budget_violations: dict[str, int]
    order_preserved: bool
    verification_calls: int = Field(..., ge=0)
    nodes_visited: int = Field(default=0, ge=0)
    runtime_ms: float = Field(..., ge=0.0)
    rendered_prompts: dict[str, FormattedPrompt] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    """Single model prediction scored against an example's reference answer."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    document_id: str | None = None
    condition: EvaluationCondition
    language: str
    budget: int | None
    model_name: str
    prompt_token_count: int
    reserved_output_tokens: int = 0
    effective_context_limit: int | None = None
    context_limit_exceeded: bool = False
    prediction_text: str
    reference_answer: str | None
    correct: bool | None
    score: float | None = None
    information_retention_ratio: float
    partial_retention_ratio: float = 1.0
    answer_evidence_retention: float | None = None
    empty_context_retained: bool = False
    mandatory_preserved: bool
    budget_violated: bool
    infeasible: bool = False
    optimality_status: OptimalityStatus | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConfidenceInterval(BaseModel):
    """Point estimate with lower and upper confidence bounds."""

    model_config = ConfigDict(frozen=True)

    estimate: float
    lower: float
    upper: float
    confidence_level: float = 0.95
    method: str


class PairedTestResult(BaseModel):
    """Result of a paired statistical hypothesis test."""

    model_config = ConfigDict(frozen=True)

    test_name: str
    n_pairs: int
    statistic: float
    p_value: float
    adjusted_p_value: float | None = None
    effect_size: float | None = None
    notes: str = ""
